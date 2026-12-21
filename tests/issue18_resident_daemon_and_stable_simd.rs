#![forbid(unsafe_code)]

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use franken_ocr::error::{FocrError, FocrResult};
use franken_ocr::native_engine::RecognizedDocument;
use franken_ocr::resident::{
    PROTOCOL, ResidentDaemonConfig, ResidentModelCache, ResidentWorkerBackend, crop_region_image,
    decode_base64, encode_base64, run_daemon_with_config,
};
use image::{DynamicImage, GenericImageView, ImageBuffer, ImageFormat, Rgb};
use serde_json::json;

#[cfg(unix)]
use franken_ocr::resident::{
    serve_unix_socket_with_backend, try_recognize_regions_batch_unix, try_recognize_unix,
};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

fn unique_tmp_path(prefix: &str, ext: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "focr-{prefix}-{}-{seq}-{}.{ext}",
        std::process::id(),
        nanos % 1_000_000_000
    ))
}

fn make_deterministic_test_png() -> (DynamicImage, Vec<u8>) {
    let img: ImageBuffer<Rgb<u8>, Vec<u8>> = ImageBuffer::from_fn(160, 120, |x, y| {
        let qx = u8::try_from(x / 80).unwrap_or(0);
        let qy = u8::try_from(y / 60).unwrap_or(0);
        let r = qx.wrapping_mul(90).wrapping_add((x % 64) as u8);
        let g = qy.wrapping_mul(110).wrapping_add((y % 64) as u8);
        let b = (qx.wrapping_mul(37))
            .wrapping_add(qy.wrapping_mul(73))
            .wrapping_add(((x ^ y) % 32) as u8);
        Rgb([r, g, b])
    });
    let dyn_img = DynamicImage::ImageRgb8(img);
    let mut png_bytes = Vec::new();
    dyn_img
        .write_to(&mut std::io::Cursor::new(&mut png_bytes), ImageFormat::Png)
        .expect("encode deterministic test PNG");
    (dyn_img, png_bytes)
}

fn encode_png_bytes(img: &DynamicImage) -> Vec<u8> {
    let mut buf = Vec::new();
    img.write_to(&mut std::io::Cursor::new(&mut buf), ImageFormat::Png)
        .expect("encode crop PNG");
    buf
}

fn deterministic_crop_digest(model_id: &str, img: &DynamicImage) -> RecognizedDocument {
    let (w, h) = img.dimensions();
    let rgb = img.to_rgb8();
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in model_id.as_bytes() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    for &b in rgb.as_raw() {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    let text = format!("model={model_id} dims={w}x{h} fnv1a={hash:016x}");
    RecognizedDocument {
        markdown: text.clone(),
        raw: format!("<raw>{text}</raw>"),
        layout: Vec::new(),
    }
}

struct MockMultiModelBackend {
    hydrate_calls: AtomicU64,
    single_calls: AtomicU64,
    batch_calls: AtomicU64,
}

impl MockMultiModelBackend {
    fn new() -> Self {
        Self {
            hydrate_calls: AtomicU64::new(0),
            single_calls: AtomicU64::new(0),
            batch_calls: AtomicU64::new(0),
        }
    }
}

struct MockHandle {
    model_id: String,
}

impl ResidentWorkerBackend for MockMultiModelBackend {
    type Handle = MockHandle;

    fn hydrate(&self, model_root: &Path) -> FocrResult<Self::Handle> {
        self.hydrate_calls.fetch_add(1, Ordering::Relaxed);
        let model_id = model_root
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_owned();
        Ok(MockHandle { model_id })
    }

    fn recognize_image(
        &self,
        handle: &Self::Handle,
        _model_root: &Path,
        img: DynamicImage,
    ) -> FocrResult<RecognizedDocument> {
        self.single_calls.fetch_add(1, Ordering::Relaxed);
        Ok(deterministic_crop_digest(&handle.model_id, &img))
    }

    fn recognize_regions_batch(
        &self,
        handle: &Self::Handle,
        _model_root: &Path,
        crops: Vec<DynamicImage>,
    ) -> FocrResult<Vec<RecognizedDocument>> {
        self.batch_calls.fetch_add(1, Ordering::Relaxed);
        Ok(crops
            .iter()
            .map(|crop| deterministic_crop_digest(&handle.model_id, crop))
            .collect())
    }

    fn model_id(&self, handle: &Self::Handle, _model_root: &Path) -> String {
        handle.model_id.clone()
    }
}

#[cfg(unix)]
fn wait_for_socket(path: &Path) {
    for _ in 0..200 {
        if path.exists() {
            return;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    panic!("unix socket did not appear at {}", path.display());
}

#[cfg(unix)]
fn raw_unix_request(socket_path: &Path, payload: &serde_json::Value) -> serde_json::Value {
    use std::os::unix::net::UnixStream;
    let mut stream = UnixStream::connect(socket_path).expect("connect raw unix stream");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .expect("set read timeout");
    stream
        .write_all(format!("{payload}\n").as_bytes())
        .and_then(|()| stream.flush())
        .expect("write raw unix request");
    let mut response = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        let n = stream.read(&mut buf).expect("read raw unix reply");
        if n == 0 {
            break;
        }
        response.extend_from_slice(&buf[..n]);
        if let Some(pos) = response.iter().position(|&b| b == b'\n') {
            response.truncate(pos);
            break;
        }
    }
    serde_json::from_slice(&response).expect("parse raw unix JSON reply")
}

#[test]
fn base64_roundtrip_and_negative_controls() {
    for len in 0..=67 {
        let data: Vec<u8> = (0..len)
            .map(|i| u8::try_from((i * 37 + 13) % 256).unwrap_or(0))
            .collect();
        let encoded = encode_base64(&data);
        let decoded = decode_base64(&encoded).expect("decode valid base64");
        assert_eq!(decoded, data, "roundtrip mismatch at len {len}");
    }
    // Whitespace inside base64 is tolerated; malformed lengths/bytes fail closed.
    assert_eq!(decode_base64(" SGVs\nbG8= ").expect("whitespace"), b"Hello");
    assert!(matches!(
        decode_base64("abc"),
        Err(FocrError::InputDecode(_))
    ));
    assert!(matches!(
        decode_base64("ab!d"),
        Err(FocrError::InputDecode(_))
    ));
}

#[test]
fn simd_dispatch_active_and_matches_scalar_oracle() {
    let tier = franken_ocr::simd::detected_tier();
    let tiers = franken_ocr::simd::available_tiers();
    assert!(!tiers.is_empty());
    assert!(tiers.contains(&tier));

    let report = franken_ocr::simd::selftest();
    assert!(
        report.all_ok,
        "SIMD selftest failed on tier {:?}: {:?}",
        report.hardware_selected, report.cases
    );
    assert!(report.route_consistent);

    // Odd K and M/N dimensions match scalar bit-for-bit.
    let (m, k, n) = (5, 37, 7);
    let a_i8: Vec<i8> = (0..m * k)
        .map(|i| i8::try_from(((i * 19) % 251) as i32 - 125).unwrap_or(0))
        .collect();
    let a_u8: Vec<u8> = (0..m * k)
        .map(|i| u8::try_from((i * 29 + 7) % 256).unwrap_or(0))
        .collect();
    let b_i8: Vec<i8> = (0..n * k)
        .map(|i| i8::try_from(((i * 13 + 3) % 241) as i32 - 120).unwrap_or(0))
        .collect();

    let mut out_s8 = vec![0i32; m * n];
    let mut ref_s8 = vec![0i32; m * n];
    franken_ocr::simd::igemm_s8s8(&a_i8, &b_i8, m, k, n, &mut out_s8);
    franken_ocr::simd::scalar::igemm_s8s8(&a_i8, &b_i8, m, k, n, &mut ref_s8);
    assert_eq!(out_s8, ref_s8, "igemm_s8s8 must match scalar bit-for-bit");

    let mut out_u8 = vec![0i32; m * n];
    let mut ref_u8 = vec![0i32; m * n];
    franken_ocr::simd::igemm_u8s8(&a_u8, &b_i8, m, k, n, &mut out_u8);
    franken_ocr::simd::scalar::igemm_u8s8(&a_u8, &b_i8, m, k, n, &mut ref_u8);
    assert_eq!(out_u8, ref_u8, "igemm_u8s8 must match scalar bit-for-bit");
}

#[test]
fn daemon_config_rejects_zero_max_resident_models() {
    let err = run_daemon_with_config(ResidentDaemonConfig {
        default_model_root: None,
        unix_socket: None,
        max_resident_models: 0,
        max_resident_bytes: None,
    })
    .expect_err("zero max_resident_models must be refused");
    assert!(matches!(err, FocrError::Usage(_)));
}

#[test]
fn lru_cache_eviction_order_is_deterministic() {
    let mut cache: ResidentModelCache<String> = ResidentModelCache::new(2);
    let m1 = Path::new("/virtual/got-ocr2");
    let m2 = Path::new("/virtual/onechart");
    let m3 = Path::new("/virtual/smolvlm2");

    let (h, hit) = cache
        .get_or_load(m1, "fp", |_| Ok("got".to_owned()))
        .expect("load m1");
    assert_eq!(h, "got");
    assert!(!hit);

    let (_, hit) = cache
        .get_or_load(m2, "fp", |_| Ok("onechart".to_owned()))
        .expect("load m2");
    assert!(!hit);

    // Touch m1 so m2 becomes LRU.
    let (_, hit) = cache
        .get_or_load(m1, "fp", |_| panic!("m1 should be warm"))
        .expect("hit m1");
    assert!(hit);

    // Loading m3 must evict m2, keeping m1 warm.
    let (_, hit) = cache
        .get_or_load(m3, "fp", |_| Ok("smolvlm2".to_owned()))
        .expect("load m3");
    assert!(!hit);
    assert_eq!(cache.stats().evictions, 1);
    assert_eq!(cache.stats().resident_count, 2);

    // m1 is still warm; m2 triggers eviction of m3.
    let (_, hit) = cache
        .get_or_load(m1, "fp", |_| panic!("m1 must still be warm"))
        .expect("hit m1 again");
    assert!(hit);

    let (_, hit) = cache
        .get_or_load(m2, "fp", |_| Ok("onechart-reloaded".to_owned()))
        .expect("reload m2");
    assert!(!hit);
    assert_eq!(cache.stats().loads, 4);
    assert_eq!(cache.stats().warm_hits, 2);
    assert_eq!(cache.stats().evictions, 2);
}

#[cfg(unix)]
#[test]
fn unix_socket_daemon_0600_multi_model_lru_and_batched_regions_parity() {
    use std::os::unix::fs::PermissionsExt;

    let socket_path = unique_tmp_path("i18-lru3", "sock");
    let shutdown = Arc::new(AtomicBool::new(false));
    let backend = Arc::new(MockMultiModelBackend::new());

    let srv_sock = socket_path.clone();
    let srv_shutdown = Arc::clone(&shutdown);
    let srv_backend = Arc::clone(&backend);
    let handle = std::thread::spawn(move || {
        serve_unix_socket_with_backend(
            &srv_sock,
            None,
            3,
            Duration::from_secs(30),
            srv_shutdown,
            srv_backend,
        )
    });

    wait_for_socket(&socket_path);

    // 1. Verify strict 0600 permissions on the Unix domain socket.
    let mode = std::fs::metadata(&socket_path)
        .expect("stat unix socket")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(mode, 0o600, "Unix socket permissions must be 0600");

    let (full_img, png_bytes) = make_deterministic_test_png();
    let got_root = Path::new("/virtual/models/got-ocr2");
    let onechart_root = Path::new("/virtual/models/onechart");
    let smol_root = Path::new("/virtual/models/smolvlm2");

    // 2. Cold-load all 3 models into the single multi-model daemon (`max_resident_models = 3`).
    let r1 = try_recognize_unix(&socket_path, got_root, &png_bytes, json!({})).expect("got cold");
    assert_eq!(r1.model_id, "got-ocr2");
    assert!(!r1.warm_model_hit);
    assert_eq!(r1.resident_models, 1);

    let r2 = try_recognize_unix(&socket_path, onechart_root, &png_bytes, json!({}))
        .expect("onechart cold");
    assert_eq!(r2.model_id, "onechart");
    assert!(!r2.warm_model_hit);
    assert_eq!(r2.resident_models, 2);

    let r3 =
        try_recognize_unix(&socket_path, smol_root, &png_bytes, json!({})).expect("smolvlm2 cold");
    assert_eq!(r3.model_id, "smolvlm2");
    assert!(!r3.warm_model_hit);
    assert_eq!(r3.resident_models, 3);
    assert_eq!(r3.cache_loads, 3);
    assert_eq!(r3.cache_evictions, 0);

    // 3. Alternate across all 3 models 6 times -> ZERO rehydration, ZERO evictions!
    for &(root, expected_id) in &[
        (smol_root, "smolvlm2"),
        (got_root, "got-ocr2"),
        (onechart_root, "onechart"),
        (got_root, "got-ocr2"),
        (smol_root, "smolvlm2"),
        (onechart_root, "onechart"),
    ] {
        let reply =
            try_recognize_unix(&socket_path, root, &png_bytes, json!({})).expect("warm alternate");
        assert_eq!(reply.model_id, expected_id);
        assert!(
            reply.warm_model_hit,
            "model {expected_id} should remain warm without rehydration"
        );
        assert_eq!(reply.cache_loads, 3);
        assert_eq!(reply.cache_evictions, 0);
        assert_eq!(reply.resident_models, 3);
    }
    assert_eq!(backend.hydrate_calls.load(Ordering::Relaxed), 3);

    // 4. Batched in-memory region OCR (`op: ocr_regions_batch`) must match
    //    sequential per-crop `op: ocr` byte-for-byte in a single batch call!
    let regions = [
        [0, 0, 80, 60],
        [80, 0, 160, 60],
        [0, 60, 80, 120],
        [80, 60, 160, 120],
    ];
    let batch_reply =
        try_recognize_regions_batch_unix(&socket_path, got_root, &png_bytes, &regions, json!({}))
            .expect("ocr_regions_batch");
    assert_eq!(batch_reply.model_id, "got-ocr2");
    assert!(batch_reply.warm_model_hit);
    assert_eq!(batch_reply.cache_loads, 3);
    assert_eq!(batch_reply.cache_evictions, 0);
    assert_eq!(batch_reply.regions.len(), regions.len());
    assert_eq!(backend.batch_calls.load(Ordering::Relaxed), 1);

    for (idx, &bbox) in regions.iter().enumerate() {
        let crop = crop_region_image(&full_img, bbox).expect("local reference crop");
        let crop_png = encode_png_bytes(&crop);
        let seq_reply = try_recognize_unix(&socket_path, got_root, &crop_png, json!({}))
            .expect("sequential per-crop ocr");
        let batched = &batch_reply.regions[idx];
        assert_eq!(batched.index, idx);
        assert_eq!(batched.bbox, bbox);
        assert_eq!(
            batched.document.markdown.as_bytes(),
            seq_reply.document.markdown.as_bytes(),
            "region {idx} markdown must match sequential per-crop byte-for-byte"
        );
        assert_eq!(
            batched.document.raw.as_bytes(),
            seq_reply.document.raw.as_bytes(),
            "region {idx} raw output must match sequential per-crop byte-for-byte"
        );
    }

    // 5. Negative controls: empty regions, inverted bbox, out-of-bounds bbox, bad base64, bad op.
    let err_empty =
        try_recognize_regions_batch_unix(&socket_path, got_root, &png_bytes, &[], json!({}))
            .expect_err("empty regions must fail");
    assert!(matches!(err_empty, FocrError::Usage(_)));

    let err_inv = try_recognize_regions_batch_unix(
        &socket_path,
        got_root,
        &png_bytes,
        &[[80, 10, 40, 50]],
        json!({}),
    )
    .expect_err("inverted bbox must fail");
    assert!(matches!(err_inv, FocrError::Usage(_)));

    let err_oob = try_recognize_regions_batch_unix(
        &socket_path,
        got_root,
        &png_bytes,
        &[[0, 0, 200, 60]],
        json!({}),
    )
    .expect_err("out-of-bounds bbox must fail");
    assert!(matches!(err_oob, FocrError::Usage(_)));

    let bad_b64 = raw_unix_request(
        &socket_path,
        &json!({
            "protocol": PROTOCOL,
            "op": "ocr",
            "version": env!("CARGO_PKG_VERSION"),
            "model_root": got_root.to_string_lossy(),
            "image_b64": "not-valid!!!",
            "options": {},
        }),
    );
    assert_eq!(bad_b64.get("ok").and_then(|v| v.as_bool()), Some(false));

    let bad_op = raw_unix_request(
        &socket_path,
        &json!({
            "protocol": PROTOCOL,
            "op": "bogus_op",
            "version": env!("CARGO_PKG_VERSION"),
            "model_root": got_root.to_string_lossy(),
            "image_b64": encode_base64(&png_bytes),
            "options": {},
        }),
    );
    assert_eq!(bad_op.get("ok").and_then(|v| v.as_bool()), Some(false));

    shutdown.store(true, Ordering::Release);
    let final_stats = handle
        .join()
        .expect("server thread join")
        .expect("server clean shutdown");
    assert_eq!(final_stats.loads, 3);
    assert_eq!(final_stats.evictions, 0);
    assert_eq!(final_stats.resident_count, 3);
}
