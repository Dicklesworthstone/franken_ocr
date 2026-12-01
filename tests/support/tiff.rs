//! Small, spec-authored TIFF fixtures, independent of the production index.
//! Each directory is one uncompressed 8-bit grayscale page. Both byte orders
//! and BigTIFF use absolute offsets; pixel data follows the entire IFD chain.

pub fn grayscale(pages: &[(u32, u32, u16, &[u8])], big: bool, little: bool) -> Vec<u8> {
    fn put(bytes: &mut Vec<u8>, value: u64, size: usize, little: bool) {
        if little {
            bytes.extend_from_slice(&value.to_le_bytes()[..size]);
        } else {
            bytes.extend_from_slice(&value.to_be_bytes()[8 - size..]);
        }
    }
    let header = if big { 16 } else { 8 };
    let count_size = if big { 8 } else { 2 };
    let entry_size = if big { 20 } else { 12 };
    let pointer_size = if big { 8 } else { 4 };
    let directory_size = count_size + 10 * entry_size + pointer_size;
    let mut data_offset = header + pages.len() * directory_size;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(if little { b"II" } else { b"MM" });
    put(&mut bytes, if big { 43 } else { 42 }, 2, little);
    if big {
        put(&mut bytes, 8, 2, little);
        put(&mut bytes, 0, 2, little);
    }
    put(&mut bytes, header as u64, pointer_size, little);
    for (i, &(width, height, orientation, pixels)) in pages.iter().enumerate() {
        assert_eq!(pixels.len(), width as usize * height as usize);
        put(&mut bytes, 10, count_size, little);
        let tags = [
            (256, 4, u64::from(width)),
            (257, 4, u64::from(height)),
            (258, 3, 8),
            (259, 3, 1),
            (262, 3, 1),
            (273, if big { 16 } else { 4 }, data_offset as u64),
            (274, 3, u64::from(orientation)),
            (277, 3, 1),
            (278, 4, u64::from(height)),
            (279, if big { 16 } else { 4 }, pixels.len() as u64),
        ];
        for (tag, kind, value) in tags {
            put(&mut bytes, tag, 2, little);
            put(&mut bytes, kind, 2, little);
            put(&mut bytes, 1, if big { 8 } else { 4 }, little);
            let size = match kind {
                3 => 2,
                4 => 4,
                _ => 8,
            };
            put(&mut bytes, value, size, little);
            bytes.resize(bytes.len() + pointer_size - size, 0);
        }
        let next = if i + 1 < pages.len() {
            header + (i + 1) * directory_size
        } else {
            0
        };
        put(&mut bytes, next as u64, pointer_size, little);
        data_offset += pixels.len();
    }
    for &(_, _, _, pixels) in pages {
        bytes.extend_from_slice(pixels);
    }
    bytes
}
