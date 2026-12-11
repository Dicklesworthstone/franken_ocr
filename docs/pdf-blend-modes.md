# Native PDF blend modes

The native page renderer supports the sixteen standard blend modes for its
existing vector, text and image painting subset. This covers the darkening,
highlighting and color effects used by ordinary document generators without
adding a rendering process or a runtime dependency.

## Supported contract

`BM` in an invoked `ExtGState` selects `Normal`, `Multiply`, `Screen`, `Overlay`,
`Darken`, `Lighten`, `ColorDodge`, `ColorBurn`, `HardLight`, `SoftLight`,
`Difference`, `Exclusion`, `Hue`, `Saturation`, `Color` or `Luminosity`.
`Compatible` is an alias of `Normal`. An array selects its first recognized
name, or `Normal` when none is recognized. Indirect names, arrays and graphics
states are resolved. Malformed entries and unknown standalone names produce a
diagnostic. Unused resource entries do not change the page's rendering route.

The implementation follows [ISO 32000-1](https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf),
sections 11.3.5, 11.3.6 and 11.6.3, with the corrected `ColorDodge` and
`ColorBurn` boundaries from section 3.1 of the
[Adobe June 2009 supplement](https://www.adobe.com/content/dam/cc1/en/devnet/pdf/pdfs/adobe_supplement_iso32000_1.pdf).
In particular, `ColorDodge(0, 1)` is zero and `ColorBurn(1, 0)` is one.
The [W3C compositing specification](https://www.w3.org/TR/compositing-1/#blending)
provides another primary specification of these corrected functions.

All blend functions operate in the renderer's admitted RGB space. Device CMYK
paint uses the existing conversion to RGB; this feature does not introduce a
CMYK or ICC blend space. Truly achromatic pages can retain one color channel
because their RGB components remain equal under every supported mode. Colored
paint or an image conservatively selects RGB, even when a later operation
paints gray. Preflight examines the expanded operations of invoked nested Forms
and their scoped resource aliases.

The page starts transparent. For source color `Cs`, source alpha `as`, backdrop
color `Cb` and backdrop alpha `ab`, the new premultiplied color is:

```text
as * (1 - ab) * Cs + as * ab * Blend(Cb, Cs) + (1 - as) * ab * Cb
```

The backdrop is unpremultiplied before evaluating the blend function. White is
added only when producing the final image. A first red object in `Screen` mode
therefore paints red onto an unpainted page; explicit white paint is an actual
backdrop and behaves differently. Images combine constant opacity with their
supported image soft mask. Interpolation keeps premultiplied color and alpha
at the same precision before unpremultiplication, preventing a hidden color in
a fully transparent image pixel from leaking into the blend.

Graphics-state save/restore, clipping, nested Forms, atomic fill/stroke painting
and the supported text-knockout behavior apply to blend modes. The text-object
lookahead accounts for a mode first selected after earlier glyphs in the same
`BT`/`ET` object. Existing restrictions remain: Form transparency groups,
knockout page groups, page blend spaces other than the default or `DeviceRGB`,
graphics-state soft masks, overprint and unsupported fonts/operators still
produce diagnostics. This feature does not silently approximate those inputs.

## Storage and limits

Pages that use only `Normal` retain the existing byte-backed compositor and its
exact output. A page that uses another blend mode stores premultiplied color
and alpha at sixteen bits per component. It allocates either gray/alpha or
RGB/alpha, without retaining an unused byte-backed page alongside it.

The existing 256 MiB raster budget includes the live page, an object backdrop,
its coverage tracking and all unique live clipping masks. Admission also checks
the page buffer plus final output, and temporary state is released before that
output is allocated. The separate existing image-decoding and font budgets
still apply; 256 MiB is not a process-wide memory limit. A page that exceeds
these bounds is refused. Sixteen-bit intermediate quantization can move a
final eight-bit component by one level at a rounding boundary.

## Independent CPU oracle coverage

The fixtures were captured on 2026-12-11 using **PyMuPDF 1.27.2.2 / MuPDF
1.27.2**, the pin in `docs/truth-pack/PINNED_SOURCES.md`, and independently
checked with **Poppler 26.05.0**. There is no model-weight or GPU dependency in
these tests.

The executable regressions in `src/pdf_vector.rs` use a 100 by 100 point page
and sample its interior at both 72 DPI (`render`) and 300 DPI
(`render_for_ocr`). Opaque RGB backdrop `(0.2, 0.6, 0.8)` and source
`(0.8, 0.4, 0.2)` have frozen values for all sixteen modes from pinned MuPDF;
Poppler and native output agree within one eight-bit component value. A second
sixteen-mode fixture uses backdrop alpha 0.4 and source alpha 0.6, checking the
full ISO alpha equation against Poppler within one level. Gray-only fixtures
check `Multiply`, `Screen` and all four nonseparable modes while asserting that
the actual output stays grayscale.

Additional render regressions exercise transparent versus explicitly white
backdrops, clipping and `q`/`Q`, overlapping stroke segments, combined
fill/stroke objects, late text-object blend changes, indirect fallback arrays
inside nested Forms, and simultaneous memory accounting. Image tests cover
the pure-image page dispatch, source-scan extraction and a soft-mask gradient
with invisible colored neighbors. `tests/mixed_pdf.rs` passes a complete
blended path-and-scan page through the OCR callback at OCR resolution.

### Pinned MuPDF disagreement: DISC-PDF-001

The two independent renderers do not agree on every translucent case. In the
two-rectangle fixture above, pinned MuPDF's nonisolated path for the four
nonseparable modes differs materially from Poppler and the ISO equation:

| Mode | MuPDF, `alpha=False` | Poppler | MuPDF with the source in one isolated RGB Form, RGBA flattened onto white |
| --- | --- | --- | --- |
| Hue | (209, 140, 105) | (191, 147, 124) | (193, 147, 125) |
| Saturation | (160, 156, 154) | (155, 158, 161) | (156, 159, 162) |
| Color | (220, 137, 93) | (191, 147, 124) | (193, 147, 125) |
| Luminosity | (172, 152, 142) | (155, 158, 161) | (156, 159, 162) |

Adding an explicit `DeviceRGB` page group does not remove the nonisolated
difference. Rendering to RGBA and adding the remaining white coverage also
does not remove it. Isolating just the source rectangle gives the values in
the last column, within two levels of the ISO/Poppler result. This is an oracle
diagnostic: the native renderer continues to refuse Form transparency groups.
It does not admit them merely because the probe uses one.

The discrepancy also affects the masked-image probe. Over an opaque RGB
`(0.2, 0.6, 0.8)` backdrop, a fully covered blue source with `Screen` and
constant alpha 0.6 has ISO output `(51, 153, 235)`, Poppler output
`(51, 153, 234)` and pinned MuPDF output `(67, 177, 251)` in the image fixture.
The native interpolation regression checks the ISO/Poppler endpoint plus the
absence of invisible red leakage and a monotonic soft edge. It does not claim
that different renderers use identical interpolation grids.

The native implementation retains the full ISO compositing equation. These
tests do **not** establish full MuPDF raster parity, L0 preprocessing parity
or a measured OCR quality delta. That larger question remains open under
`bd-0a7.4`; the observed difference is recorded in
[the discrepancy ledger](DISCREPANCIES.md#disc-pdf-001-native-pdf-blends-and-the-pinned-mupdf-nonisolated-path).

### Reproduce the reference split

The following model-free probe builds its PDF bytes without either renderer,
compares both output-alpha paths, and changes only source isolation. Run it
with the pinned PyMuPDF installed in an isolated Python environment and
Poppler 26.05.0's `pdftoppm` on `PATH`. Pillow is only used to read the returned
PPM pixels. It does not resize or alter them. This is an offline verification
recipe, not a product dependency.

```python
import hashlib
import io
import subprocess

import pymupdf
from PIL import Image

assert pymupdf.version[:2] == ("1.27.2.2", "1.27.2")
print(subprocess.run(["pdftoppm", "-v"], capture_output=True,
                     text=True, check=True).stderr.splitlines()[0])


def fixture(mode, isolated=False, explicit_page_group=False):
    source = b"0.8 0.4 0.2 rg 0 0 100 100 re f"
    content = b"/B gs 0.2 0.6 0.8 rg 0 0 100 100 re f /M gs "
    content += b"/F Do" if isolated else source
    group = b"/Group << /S /Transparency /CS /DeviceRGB /I true >>"

    def stream(dictionary, data):
        return (b"<< " + dictionary + f" /Length {len(data)} >>\nstream\n".encode()
                + data + b"\nendstream")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] "
        + (group if explicit_page_group else b"")
        + b" /Resources << /ExtGState << /B << /ca 0.4 >> "
        + f"/M << /BM /{mode} /ca 0.6 >> >>".encode()
        + (b" /XObject << /F 5 0 R >>" if isolated else b"")
        + b" >> /Contents 4 0 R >>",
        stream(b"", content),
    ]
    if isolated:
        objects.append(stream(b"/Type /XObject /Subtype /Form "
                              b"/BBox [0 0 100 100] /Resources << >> " + group, source))
    data = b"%PDF-1.7\n"
    offsets = []
    for index, obj in enumerate(objects, 1):
        offsets.append(len(data))
        data += f"{index} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(data)
    count = len(objects) + 1
    data += f"xref\n0 {count}\n0000000000 65535 f \n".encode()
    data += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    data += f"trailer << /Size {count} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF".encode()
    return data


for page_group, isolated in [(False, False), (True, False), (True, True)]:
    for mode in ["Hue", "Saturation", "Color", "Luminosity"]:
        data = fixture(mode, isolated, page_group)
        doc = pymupdf.open(stream=data, filetype="pdf")
        rgb = doc[0].get_pixmap(colorspace=pymupdf.csRGB, alpha=False).pixel(50, 50)
        rgba = doc[0].get_pixmap(colorspace=pymupdf.csRGB, alpha=True).pixel(50, 50)
        white = tuple(c + 255 - rgba[3] for c in rgba[:3])
        ppm = subprocess.run(["pdftoppm", "-r", "72", "-singlefile", "-"],
                             input=data, capture_output=True, check=True).stdout
        poppler = Image.open(io.BytesIO(ppm)).getpixel((50, 50))
        print(mode, page_group, isolated, hashlib.sha256(data).hexdigest(),
              "MuPDF RGB", rgb, "RGBA on white", white, "Poppler", poppler)
```
