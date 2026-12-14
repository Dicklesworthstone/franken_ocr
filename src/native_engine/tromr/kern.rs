//! Deterministic Humdrum **kern projection of TrOMR's semantic vocabulary.
//!
//! Notation: <https://www.humdrum.org/rep/kern/>, multiple stops and spine
//! rules: <https://www.humdrum.org/guide/ch06/> and
//! <https://www.humdrum.org/guide/ch02/>. This serializer does not change
//! the recognition graph or numerical kernels.

use std::collections::{BTreeMap, BTreeSet};

use super::{duration_info, key_alteration, key_fifths, split_pitch_duration};
use crate::error::{FocrError, FocrResult};

// The MusicXML grid rounds 512th rests. This grid represents every
// vocabulary duration, including dotted 512ths, exactly.
const WHOLE: u64 = 1024;
const QUARTER: u64 = WHOLE / 4;
const MAX_EVENTS: usize = 100_000;

struct Duration {
    ticks: u64,
    reciprocal: String,
}

impl Duration {
    fn from_info((kind, _, dotted): (&str, u32, bool)) -> Self {
        let (reciprocal, ticks) = match kind {
            "long" => ("00", 4 * WHOLE),
            "breve" => ("0", 2 * WHOLE),
            "whole" => ("1", WHOLE),
            "half" => ("2", WHOLE / 2),
            "quarter" => ("4", WHOLE / 4),
            "eighth" => ("8", WHOLE / 8),
            "16th" => ("16", WHOLE / 16),
            "32nd" => ("32", WHOLE / 32),
            "64th" => ("64", WHOLE / 64),
            "128th" => ("128", WHOLE / 128),
            "256th" => ("256", WHOLE / 256),
            "512th" => ("512", WHOLE / 512),
            _ => unreachable!("duration_info only returns known duration types"),
        };
        Self {
            ticks: if dotted { ticks * 3 / 2 } else { ticks },
            reciprocal: format!("{reciprocal}{}", if dotted { "." } else { "" }),
        }
    }
}

struct Event {
    onset: u64,
    token: String,
}

#[derive(Default)]
struct Staff {
    events: Vec<Event>,
    interpretations: BTreeMap<u64, Vec<String>>,
    barlines: BTreeSet<u64>,
    end: u64,
}

impl Staff {
    fn interpretation(&mut self, token: String) {
        self.interpretations
            .entry(self.end)
            .or_default()
            .push(token);
    }

    fn push(&mut self, ticks: u64, token: String) -> FocrResult<()> {
        if self.events.len() >= MAX_EVENTS {
            return Err(invalid("staff expands to more than 100000 timed events"));
        }
        let end = self
            .end
            .checked_add(ticks)
            .ok_or_else(|| invalid("staff duration overflows the exact timing grid"))?;
        self.events.push(Event {
            onset: self.end,
            token,
        });
        self.end = end;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Pitch {
    step: char,
    octave: u8,
    accidental: Option<i32>,
}

struct Atom {
    pitch: Option<Pitch>,
    duration: Duration,
}

fn invalid(detail: impl std::fmt::Display) -> FocrError {
    FocrError::InputDecode(format!(
        "tromr kern: {detail}; correct the semantic stream or export MusicXML/semantic instead"
    ))
}

fn beats(ticks: u64) -> String {
    let (mut numerator, mut denominator) = (ticks, QUARTER);
    while denominator > 1 && numerator % 2 == 0 {
        numerator /= 2;
        denominator /= 2;
    }
    if denominator == 1 {
        numerator.to_string()
    } else {
        format!("{numerator}/{denominator}")
    }
}

fn atom(text: &str) -> FocrResult<Atom> {
    if let Some(duration) = text.strip_prefix("rest-") {
        return duration_info(duration)
            .map(|info| Atom {
                pitch: None,
                duration: Duration::from_info(info),
            })
            .ok_or_else(|| invalid(format!("unknown rest duration in {text:?}")));
    }
    let (head, info) = split_pitch_duration(text)
        .ok_or_else(|| invalid(format!("unknown note or duration {text:?}")))?;
    let duration = Duration::from_info(info);
    if head == "nonote" {
        return Ok(Atom {
            pitch: None,
            duration,
        });
    }
    let pitch = head
        .strip_prefix("note-")
        .ok_or_else(|| invalid(format!("unknown pitched atom {text:?}")))?;
    let bytes = pitch.as_bytes();
    if bytes.len() < 2 || !(b'A'..=b'G').contains(&bytes[0]) || !bytes[1].is_ascii_digit() {
        return Err(invalid(format!("expected a pitch A0..G9 in {text:?}")));
    }
    let accidental = match &pitch[2..] {
        "" => None,
        "#" => Some(1),
        "##" => Some(2),
        "b" => Some(-1),
        "bb" => Some(-2),
        "N" => Some(0),
        _ => return Err(invalid(format!("unknown accidental in {text:?}"))),
    };
    Ok(Atom {
        pitch: Some(Pitch {
            step: char::from(bytes[0]),
            octave: bytes[1] - b'0',
            accidental,
        }),
        duration,
    })
}

fn pitch_token(pitch: Pitch, alteration: i32) -> String {
    let (letter, count) = if pitch.octave >= 4 {
        (pitch.step.to_ascii_lowercase(), pitch.octave - 3)
    } else {
        (pitch.step, 4 - pitch.octave)
    };
    let accidental = match alteration {
        -2 => "--",
        -1 => "-",
        0 if pitch.accidental == Some(0) => "n",
        0 => "",
        1 => "#",
        2 => "##",
        _ => unreachable!("the semantic vocabulary only has double accidentals"),
    };
    format!(
        "{}{accidental}",
        letter.to_string().repeat(usize::from(count))
    )
}

fn chord(
    text: &str,
    key: i32,
    accidentals: &mut BTreeMap<(char, u8), i32>,
) -> FocrResult<(u64, String)> {
    let atoms = text.split('|').map(atom).collect::<FocrResult<Vec<_>>>()?;
    let duration = &atoms[0].duration;
    if atoms
        .iter()
        .any(|atom| atom.duration.ticks != duration.ticks)
    {
        return Err(invalid(format!(
            "chord {text:?} has unequal durations; independent voices are required"
        )));
    }
    let rests = atoms.iter().filter(|atom| atom.pitch.is_none()).count();
    if rests == atoms.len() {
        return Ok((duration.ticks, format!("{}r", duration.reciprocal)));
    }
    if rests != 0 {
        return Err(invalid(format!(
            "chord {text:?} mixes notes and rests; independent voices are required"
        )));
    }
    // Simultaneous accidentals are resolved together, independently of the
    // order of otherwise equivalent chord members.
    let mut explicit = BTreeMap::new();
    for atom in &atoms {
        let pitch = atom.pitch.expect("all atoms are pitched");
        if let Some(alteration) = pitch.accidental {
            if explicit
                .insert((pitch.step, pitch.octave), alteration)
                .is_some_and(|previous| previous != alteration)
            {
                return Err(invalid(format!(
                    "chord {text:?} gives conflicting accidentals to the same pitch"
                )));
            }
        }
    }
    let members = atoms
        .iter()
        .map(|atom| {
            let pitch = atom.pitch.expect("all atoms are pitched");
            let alteration = explicit
                .get(&(pitch.step, pitch.octave))
                .or_else(|| accidentals.get(&(pitch.step, pitch.octave)))
                .copied()
                .unwrap_or_else(|| key_alteration(key, pitch.step));
            format!(
                "{}{}",
                atom.duration.reciprocal,
                pitch_token(pitch, alteration)
            )
        })
        .collect::<Vec<_>>();
    accidentals.extend(explicit);
    Ok((duration.ticks, members.join(" ")))
}

fn meter(text: &str) -> FocrResult<(u64, Vec<String>)> {
    let (numeric, symbol) = match text {
        "C" => ("4/4", Some("*met(c)")),
        "C/" => ("2/2", Some("*met(c|)")),
        value => (value, None),
    };
    let (numerator, denominator) = numeric
        .split_once('/')
        .and_then(|(a, b)| Some((a.parse::<u32>().ok()?, b.parse::<u32>().ok()?)))
        .filter(|(a, b)| *a > 0 && b.is_power_of_two() && u64::from(*b) <= WHOLE)
        .ok_or_else(|| invalid(format!("unsupported time signature {text:?}")))?;
    let mut tokens = vec![format!("*M{numerator}/{denominator}")];
    if let Some(symbol) = symbol {
        tokens.push(symbol.to_owned());
    }
    Ok((
        u64::from(numerator) * (WHOLE / u64::from(denominator)),
        tokens,
    ))
}

fn measure_rests(mut ticks: u64) -> FocrResult<Vec<(u64, String)>> {
    // A full-measure rest has its actual duration in **kern. Unusual meters
    // become exact rest fragments, with no guessed 4/4 or nonstandard
    // reciprocal. No pitch-bearing tie is needed.
    let parts = [
        (6144, "00."),
        (4096, "00"),
        (3072, "0."),
        (2048, "0"),
        (1536, "1."),
        (1024, "1"),
        (768, "2."),
        (512, "2"),
        (384, "4."),
        (256, "4"),
        (192, "8."),
        (128, "8"),
        (96, "16."),
        (64, "16"),
        (48, "32."),
        (32, "32"),
        (24, "64."),
        (16, "64"),
        (12, "128."),
        (8, "128"),
        (6, "256."),
        (4, "256"),
        (3, "512."),
        (2, "512"),
        (1, "1024"),
    ];
    if ticks / parts[0].0 >= MAX_EVENTS as u64 {
        return Err(invalid("time signature requires too many rest fragments"));
    }
    let mut result = Vec::new();
    for (duration, reciprocal) in parts {
        while ticks >= duration {
            result.push((duration, format!("{reciprocal}r")));
            ticks -= duration;
        }
    }
    Ok(result)
}

fn parse_staff(semantic: &str, number: usize) -> FocrResult<Staff> {
    let mut staff = Staff::default();
    let mut key = 0;
    let mut accidentals = BTreeMap::new();
    let mut measure_ticks = None;
    let mut measure_start = 0;
    let mut implicit_barline = None;
    for (event_number, text) in semantic.split('+').enumerate() {
        let text = text.trim();
        if text.is_empty() {
            continue;
        }
        let result = (|| -> FocrResult<()> {
            if let Some(clef) = text.strip_prefix("clef-") {
                let bytes = clef.as_bytes();
                if bytes.len() != 2
                    || !b"GFC".contains(&bytes[0])
                    || !(b'1'..=b'5').contains(&bytes[1])
                {
                    return Err(invalid(format!("unsupported clef {clef:?}")));
                }
                staff.interpretation(format!("*clef{clef}"));
            } else if let Some(name) = text.strip_prefix("keySignature-") {
                key = key_fifths(name)
                    .ok_or_else(|| invalid(format!("unknown key signature {name:?}")))?;
                accidentals.clear();
                let (order, suffix) = if key >= 0 {
                    ("fcgdaeb", '#')
                } else {
                    ("beadgcf", '-')
                };
                let signature = order
                    .chars()
                    .take(key.unsigned_abs() as usize)
                    .map(|step| format!("{step}{suffix}"))
                    .collect::<String>();
                staff.interpretation(format!("*k[{signature}]"));
            } else if let Some(name) = text.strip_prefix("timeSignature-") {
                let (ticks, tokens) = meter(name)?;
                measure_ticks = Some(ticks);
                for token in tokens {
                    staff.interpretation(token);
                }
            } else if text == "barline" {
                if !staff.barlines.insert(staff.end) && implicit_barline != Some(staff.end) {
                    return Err(invalid("consecutive barlines describe an empty measure"));
                }
                implicit_barline = None;
                measure_start = staff.end;
                accidentals.clear();
            } else if let Some(count) = text.strip_prefix("multirest-") {
                let count = count
                    .parse::<usize>()
                    .ok()
                    .filter(|count| *count > 0 && *count <= MAX_EVENTS)
                    .ok_or_else(|| invalid("multirest count must be between 1 and 100000"))?;
                if staff.end != measure_start {
                    return Err(invalid("multirest must start at a measure boundary"));
                }
                let ticks = measure_ticks.ok_or_else(|| {
                    invalid("multirest needs a preceding time signature to determine its duration")
                })?;
                let rests = measure_rests(ticks)?;
                if count
                    .checked_mul(rests.len())
                    .and_then(|n| n.checked_add(staff.events.len()))
                    .is_none_or(|n| n > MAX_EVENTS)
                {
                    return Err(invalid(
                        "multirest expands to more than 100000 timed events",
                    ));
                }
                for _ in 0..count {
                    for (ticks, token) in &rests {
                        staff.push(*ticks, token.clone())?;
                    }
                    staff.barlines.insert(staff.end);
                }
                implicit_barline = Some(staff.end);
                measure_start = staff.end;
                accidentals.clear();
            } else {
                let (ticks, token) = chord(text, key, &mut accidentals)?;
                staff.push(ticks, token)?;
                implicit_barline = None;
            }
            Ok(())
        })();
        if let Err(error) = result {
            return Err(match error {
                FocrError::InputDecode(detail) => FocrError::InputDecode(format!(
                    "staff {number}, semantic event {}: {detail}",
                    event_number + 1
                )),
                other => other,
            });
        }
    }
    if staff.events.is_empty() {
        return Err(invalid(format!(
            "staff {number} contains no timed notes or rests"
        )));
    }
    Ok(staff)
}

fn row<I, S>(output: &mut String, values: I)
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    for (index, value) in values.into_iter().enumerate() {
        if index != 0 {
            output.push('\t');
        }
        output.push_str(value.as_ref());
    }
    output.push('\n');
}

/// Export one TrOMR semantic stream as a self-contained Humdrum **kern file.
/// Pitches carry their sounding accidentals (including key and bar-local
/// carry); equal-duration chord members are space-separated multiple stops.
///
/// # Errors
/// Returns [`FocrError::InputDecode`] for an empty or malformed stream,
/// unsupported independent voices, or a multirest whose duration cannot be
/// established from a preceding time signature and measure boundary.
pub fn semantic_to_kern(merged: &str) -> FocrResult<String> {
    serialize(&[merged])
}

/// Export simultaneous staff streams with exact cross-staff onset alignment.
/// Input order is top-to-bottom; Humdrum spines run bottom-to-top, with the
/// original top staff identified by `*staff1`. A `.` sustains an existing
/// event; `*` fills an unchanged interpretation. No durations are rounded.
///
/// Staves must have equal total durations and barlines at identical musical
/// times. Meter labels may differ when the actual timelines agree (for
/// example 3/4 and 6/8). Partial measures are preserved; missing notes,
/// rests, ties, barlines, and independent voices are never invented.
/// `multirest-N` expands to N measures of rests in the declared meter.
///
/// # Errors
/// Returns [`FocrError::InputDecode`] for no staves, an empty staff, incompatible
/// durations or barlines, or any ambiguity described by [`semantic_to_kern`].
/// The error identifies the staff and position requiring correction.
pub fn staves_to_kern(semantics: &[String]) -> FocrResult<String> {
    let borrowed = semantics.iter().map(String::as_str).collect::<Vec<_>>();
    serialize(&borrowed)
}

fn serialize(semantics: &[&str]) -> FocrResult<String> {
    if semantics.is_empty() {
        return Err(invalid("there are no staff semantic streams to export"));
    }
    let mut staves = Vec::new();
    let mut total_events = 0;
    for (index, semantic) in semantics.iter().enumerate() {
        let staff = parse_staff(semantic, index + 1)?;
        total_events += staff.events.len();
        if total_events > MAX_EVENTS {
            return Err(invalid(
                "score expands to more than 100000 timed events across all staves",
            ));
        }
        staves.push(staff);
    }
    let first = &staves[0];
    for (index, staff) in staves.iter().enumerate().skip(1) {
        if staff.end != first.end {
            return Err(invalid(format!(
                "staff {} ends at {} quarter-note beats but staff 1 ends at {}; missing rhythm cannot be inferred",
                index + 1,
                beats(staff.end),
                beats(first.end)
            )));
        }
        if let Some(time) = staff.barlines.symmetric_difference(&first.barlines).next() {
            return Err(invalid(format!(
                "staff {} and staff 1 disagree on a barline at {} quarter-note beats",
                index + 1,
                beats(*time)
            )));
        }
    }
    let mut moments = first.barlines.clone();
    for staff in &staves {
        moments.extend(staff.events.iter().map(|event| event.onset));
        moments.extend(staff.interpretations.keys().copied());
    }
    let mut output = String::new();
    row(&mut output, std::iter::repeat_n("**kern", staves.len()));
    row(
        &mut output,
        (1..=staves.len())
            .rev()
            .map(|number| format!("*staff{number}")),
    );
    let mut next = vec![0; staves.len()];
    for moment in moments {
        if first.barlines.contains(&moment) {
            row(&mut output, std::iter::repeat_n("=", staves.len()));
        }
        let interpretations = staves
            .iter()
            .filter_map(|staff| staff.interpretations.get(&moment))
            .map(Vec::len)
            .max()
            .unwrap_or(0);
        for index in 0..interpretations {
            row(
                &mut output,
                staves.iter().rev().map(|staff| {
                    staff
                        .interpretations
                        .get(&moment)
                        .and_then(|values| values.get(index))
                        .map_or("*", String::as_str)
                }),
            );
        }
        if staves.iter().enumerate().any(|(index, staff)| {
            staff
                .events
                .get(next[index])
                .is_some_and(|event| event.onset == moment)
        }) {
            row(
                &mut output,
                staves.iter().enumerate().rev().map(|(index, staff)| {
                    if let Some(event) = staff
                        .events
                        .get(next[index])
                        .filter(|event| event.onset == moment)
                    {
                        next[index] += 1;
                        event.token.as_str()
                    } else {
                        "."
                    }
                }),
            );
        }
    }
    row(&mut output, std::iter::repeat_n("*-", staves.len()));
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exported(staves: &[&str]) -> String {
        staves_to_kern(&staves.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>()).unwrap()
    }

    fn data(output: &str) -> Vec<&str> {
        output
            .lines()
            .filter(|line| !line.starts_with(['*', '=']))
            .collect()
    }

    fn rejected(staves: &[&str], expected: &str) {
        let error = staves_to_kern(&staves.iter().map(|s| (*s).to_owned()).collect::<Vec<_>>())
            .unwrap_err();
        assert!(matches!(error, FocrError::InputDecode(_)), "{error}");
        assert!(error.to_string().contains(expected), "{error}");
        assert!(error.to_string().contains("MusicXML/semantic"), "{error}");
    }

    #[test]
    fn single_staff_golden_preserves_key_chord_and_partial_measure() {
        let semantic = "clef-G2+keySignature-GM+timeSignature-C+note-C4_quarter+note-F4_quarter+note-F4N_eighth|note-A4_eighth+note-F4_eighth+rest-eighth+barline";
        assert_eq!(
            semantic_to_kern(semantic).unwrap(),
            concat!(
                "**kern\n*staff1\n*clefG2\n*k[f#]\n*M4/4\n*met(c)\n",
                "4c\n4f#\n8fn 8a\n8f\n8r\n=\n*-\n"
            )
        );
    }

    #[test]
    fn two_staff_golden_aligns_onsets_and_places_top_staff_on_right() {
        let result = exported(&[
            "clef-G2+timeSignature-4/4+note-C5_quarter+note-D5_quarter+note-E5_half+barline",
            "clef-F4+timeSignature-4/4+note-C3_half+note-G2_quarter+rest-quarter+barline",
        ]);
        assert_eq!(
            result,
            concat!(
                "**kern\t**kern\n*staff2\t*staff1\n*clefF4\t*clefG2\n*M4/4\t*M4/4\n",
                "2C\t4cc\n.\t4dd\n4GG\t2ee\n4r\t.\n=\t=\n*-\t*-\n"
            )
        );
    }

    #[test]
    fn finest_rhythms_and_dots_align_without_musicxml_grid_rounding() {
        assert_eq!(
            data(&exported(&[
                "rest-512th+rest-512th+note-C4_hundred_twenty_eighth",
                "rest-256th+note-E4_hundred_twenty_eighth",
            ])),
            ["256r\t512r", ".\t512r", "128e\t128c"]
        );
        assert_eq!(
            data(&exported(&["rest-512th.+rest-512th.", "rest-256th.",])),
            ["256.r\t512.r", ".\t512.r"]
        );
        rejected(&["rest-512th", "rest-256th"], "1/64 quarter-note beats");
    }

    #[test]
    fn octave_and_accidental_spellings_are_absolute() {
        let semantic = (0..=9)
            .map(|octave| format!("note-C{octave}_quarter"))
            .collect::<Vec<_>>()
            .join("+");
        assert_eq!(
            data(&semantic_to_kern(&semantic).unwrap()),
            [
                "4CCCC", "4CCC", "4CC", "4C", "4c", "4cc", "4ccc", "4cccc", "4ccccc", "4cccccc"
            ]
        );
        assert_eq!(data(&semantic_to_kern(
            "note-C4##_quarter+note-D4bb_quarter+note-E4N_quarter+note-F4b_quarter+note-G4#_quarter"
        ).unwrap()), ["4c##", "4d--", "4en", "4f-", "4g#"]);
    }

    #[test]
    fn accidental_carry_is_per_octave_and_resets_at_barline_or_key_change() {
        let output = semantic_to_kern(concat!(
            "keySignature-GM+note-F4N_quarter+note-F4_quarter+note-F5_quarter+",
            "barline+note-F4_quarter+note-F4bb_quarter+note-F4_quarter+",
            "keySignature-CM+note-F4_quarter"
        ))
        .unwrap();
        assert_eq!(
            data(&output),
            ["4fn", "4f", "4ff#", "4f#", "4f--", "4f--", "4f"]
        );
        assert_eq!(
            data(&exported(&[
                "keySignature-GM+note-F4N_half",
                "keySignature-GM+note-F4_half",
            ])),
            ["2f#\t2fn"]
        );
    }

    #[test]
    fn every_key_signature_uses_circle_of_fifths_and_absolute_pitches() {
        for (key, signature, note) in [
            ("CM", "", "f"),
            ("GM", "f#", "f#"),
            ("DM", "f#c#", "f#"),
            ("AM", "f#c#g#", "f#"),
            ("EM", "f#c#g#d#", "f#"),
            ("BM", "f#c#g#d#a#", "f#"),
            ("F#M", "f#c#g#d#a#e#", "f#"),
            ("C#M", "f#c#g#d#a#e#b#", "f#"),
            ("FM", "b-", "f"),
            ("BbM", "b-e-", "f"),
            ("EbM", "b-e-a-", "f"),
            ("AbM", "b-e-a-d-", "f"),
            ("DbM", "b-e-a-d-g-", "f"),
            ("GbM", "b-e-a-d-g-c-", "f"),
            ("CbM", "b-e-a-d-g-c-f-", "f-"),
        ] {
            let result = semantic_to_kern(&format!("keySignature-{key}+note-F4_quarter")).unwrap();
            assert!(
                result.contains(&format!("\n*k[{signature}]\n")),
                "{key}: {result}"
            );
            assert_eq!(data(&result), [format!("4{note}")], "{key}");
        }
    }

    #[test]
    fn interpretations_use_star_nulls_while_other_staff_sustains() {
        let result = exported(&[
            "note-C4_quarter+clef-C3+keySignature-FM+note-D4_quarter",
            "note-C3_half",
        ]);
        assert_eq!(
            result,
            concat!(
                "**kern\t**kern\n*staff2\t*staff1\n2C\t4c\n",
                "*\t*clefC3\n*\t*k[b-]\n.\t4d\n*-\t*-\n"
            )
        );
    }

    #[test]
    fn mixed_meters_are_allowed_when_the_actual_timeline_agrees() {
        let result = exported(&[
            "timeSignature-3/4+note-C4_half.+barline",
            "timeSignature-6/8+rest-eighth+rest-eighth+rest-eighth+rest-eighth+rest-eighth+rest-eighth+barline",
        ]);
        assert!(result.contains("*M6/8\t*M3/4\n"));
        assert_eq!(data(&result).len(), 6);
        assert!(result.ends_with("=\t=\n*-\t*-\n"));
        assert!(
            semantic_to_kern("timeSignature-C/+rest-whole")
                .unwrap()
                .contains("*M2/2\n*met(c|)\n1r\n")
        );
    }

    #[test]
    fn incompatible_timeline_and_measure_structure_fail_without_padding() {
        rejected(
            &["note-C4_half", "note-C3_quarter"],
            "staff 2 ends at 1 quarter-note beats but staff 1 ends at 2",
        );
        rejected(
            &[
                "note-C4_quarter+barline+note-D4_quarter",
                "note-C3_half+barline",
            ],
            "disagree on a barline at 1 quarter-note beats",
        );
        rejected(
            &["barline+note-C4_quarter", "note-C3_quarter"],
            "barline at 0",
        );
        rejected(&["note-C4_quarter+barline+barline"], "empty measure");
    }

    #[test]
    fn empty_or_voice_ambiguous_streams_return_actionable_input_errors() {
        rejected(&[], "no staff semantic streams");
        rejected(&[""], "no timed notes or rests");
        rejected(
            &["clef-G2+keySignature-CM+timeSignature-4/4"],
            "no timed notes or rests",
        );
        rejected(&["note-C4_quarter", ""], "staff 2");
        rejected(&["note-C4_quarter|note-E4_half"], "unequal durations");
        rejected(&["note-C4_quarter|rest-quarter"], "mixes notes and rests");
        rejected(
            &["note-C4#_quarter|note-C4N_quarter"],
            "conflicting accidentals",
        );
        assert_eq!(
            data(&semantic_to_kern("nonote_quarter|rest-quarter").unwrap()),
            ["4r"]
        );
        assert_eq!(
            data(&semantic_to_kern("note-C4_quarter|note-C4#_quarter+note-C4_quarter").unwrap()),
            ["4c# 4c#", "4c#"]
        );
    }

    #[test]
    fn multirests_expand_exact_meter_and_coalesce_following_semantic_barline() {
        let output =
            semantic_to_kern("timeSignature-3/4+multirest-2+barline+note-C4_quarter").unwrap();
        assert_eq!(output, "**kern\n*staff1\n*M3/4\n2.r\n=\n2.r\n=\n4c\n*-\n");
        let irregular = semantic_to_kern("timeSignature-5/4+multirest-2").unwrap();
        assert_eq!(data(&irregular), ["1r", "4r", "1r", "4r"]);
        assert_eq!(irregular.lines().filter(|line| *line == "=").count(), 2);
        rejected(&["multirest-2"], "preceding time signature");
        rejected(
            &["timeSignature-4/4+note-C4_quarter+multirest-2"],
            "measure boundary",
        );
        rejected(
            &["timeSignature-4/4+multirest-2+barline+barline"],
            "empty measure",
        );
    }

    #[test]
    fn multirests_align_with_independently_written_note_measures() {
        let result = exported(&[
            "timeSignature-3/4+multirest-2",
            "timeSignature-3/4+note-C3_quarter+note-D3_half+barline+note-E3_half.+barline",
        ]);
        assert_eq!(data(&result), ["4C\t2.r", "2D\t.", "2.E\t2.r"]);
    }

    #[test]
    fn malformed_symbols_and_unbounded_expansion_are_rejected() {
        for semantic in [
            "note-C10_quarter",
            "note-H4_quarter",
            "note-é4_quarter",
            "note-Cé_quarter",
            "note-C4sharp_quarter",
            "note-C4_quarter..",
            "rest-triplet",
            "[EOS]",
            "clef-G9+rest-quarter",
            "keySignature-Am+rest-quarter",
            "rest-quarter|",
        ] {
            rejected(&[semantic], "staff 1, semantic event");
        }
        for meter in ["0/4", "4/0", "4/3", "4/2048", "4294967296/4", "nonsense"] {
            rejected(
                &[&format!("timeSignature-{meter}+rest-quarter")],
                "unsupported time signature",
            );
        }
        for count in ["0", "-1", "100001", "18446744073709551616"] {
            rejected(
                &[&format!("timeSignature-4/4+multirest-{count}")],
                "multirest count",
            );
        }
        rejected(
            &["timeSignature-5/4+multirest-100000"],
            "more than 100000 timed events",
        );
        rejected(
            &["timeSignature-4294967295/1+multirest-1"],
            "too many rest fragments",
        );
    }

    #[test]
    fn multirest_expansion_is_bounded_across_the_whole_score() {
        rejected(
            &[
                "timeSignature-4/4+multirest-50001",
                "timeSignature-4/4+multirest-50001",
            ],
            "across all staves",
        );
    }

    struct Trace {
        end: u64,
        bars: Vec<u64>,
        attacks: Vec<Vec<(u64, String)>>,
    }

    // Decode reciprocal notation independently of the semantic parser.
    // Each record advances to the earliest outstanding note end; a null
    // is legal only while its spine is still sounding.
    fn trace(output: &str) -> Trace {
        fn duration(token: &str) -> u64 {
            let end = token.find(|ch: char| !ch.is_ascii_digit()).unwrap();
            let digits = &token[..end];
            let base = if digits.bytes().all(|ch| ch == b'0') {
                1024 * (1 << digits.len())
            } else {
                let denominator = digits.parse::<u64>().unwrap();
                assert_eq!(1024 % denominator, 0);
                1024 / denominator
            };
            if token[end..].starts_with('.') {
                base + base / 2
            } else {
                base
            }
        }
        let mut lines = output.lines();
        let header = lines.next().unwrap().split('\t').collect::<Vec<_>>();
        assert!(!header.is_empty());
        assert!(header.iter().all(|token| *token == "**kern"));
        let mut ends = vec![0; header.len()];
        let mut now = 0;
        let mut bars = Vec::new();
        let mut attacks = vec![Vec::new(); header.len()];
        let mut terminated = false;
        for line in lines {
            assert!(!terminated, "record after the spine terminators");
            let tokens = line.split('\t').collect::<Vec<_>>();
            assert_eq!(tokens.len(), header.len(), "{line:?}");
            assert!(!tokens.iter().any(|token| token.is_empty()));
            if tokens[0] == "*-" {
                assert!(tokens.iter().all(|token| *token == "*-"));
                assert!(ends.iter().all(|end| *end == now));
                terminated = true;
            } else if tokens[0].starts_with('*') {
                assert!(tokens.iter().all(|token| token.starts_with('*')));
            } else if tokens[0].starts_with('=') {
                assert!(tokens.iter().all(|token| *token == "="));
                assert!(ends.iter().all(|end| *end == now));
                bars.push(now);
            } else {
                assert!(tokens.iter().any(|token| *token != "."));
                for (spine, token) in tokens.iter().enumerate() {
                    if *token == "." {
                        assert!(ends[spine] > now, "null at an exhausted spine: {line}");
                    } else {
                        assert_eq!(
                            ends[spine], now,
                            "attack before previous note ended: {line}"
                        );
                        let durations = token.split(' ').map(duration).collect::<Vec<_>>();
                        assert!(durations.iter().all(|ticks| *ticks == durations[0]));
                        ends[spine] += durations[0];
                        attacks[spine].push((now, (*token).to_owned()));
                    }
                }
                now = *ends.iter().min().unwrap();
            }
        }
        assert!(terminated);
        Trace {
            end: now,
            bars,
            attacks,
        }
    }

    #[test]
    fn independent_reciprocal_reader_verifies_long_uneven_three_staff_score() {
        let upper = "note-C5_quarter.+note-D5_eighth+note-E5_half+barline";
        let middle = "note-C4_sixteenth+".repeat(16) + "barline";
        let lower = "note-C3_whole+barline";
        let repeated = |measure: &str| {
            std::iter::repeat_n(measure, 64)
                .collect::<Vec<_>>()
                .join("+")
        };
        let staves = [repeated(upper), repeated(&middle), repeated(lower)];
        let output = staves_to_kern(&staves).unwrap();
        assert_eq!(output, staves_to_kern(&staves).unwrap());
        let parsed = trace(&output);
        assert_eq!(parsed.end, 64 * 1024);
        assert_eq!(
            parsed.bars,
            (1..=64).map(|bar| bar * 1024).collect::<Vec<_>>()
        );
        assert_eq!(
            parsed.attacks.iter().map(Vec::len).collect::<Vec<_>>(),
            [64, 1024, 192]
        );
        assert_eq!(
            parsed.attacks[2][..3],
            [
                (0, "4.cc".to_owned()),
                (384, "8dd".to_owned()),
                (512, "2ee".to_owned()),
            ]
        );
    }

    #[test]
    fn independent_reciprocal_reader_verifies_finest_dotted_and_long_notes() {
        let fine = trace(&exported(&[
            "rest-512th.+rest-512th.+rest-512th.+rest-512th.",
            "rest-hundred_twenty_eighth.",
        ]));
        assert_eq!(fine.end, 12);
        assert_eq!(
            fine.attacks[1]
                .iter()
                .map(|(onset, _)| *onset)
                .collect::<Vec<_>>(),
            [0, 3, 6, 9]
        );
        let long = trace(&semantic_to_kern("note-C4_long.+rest-breve+nonote_whole.").unwrap());
        assert_eq!(long.end, 6144 + 2048 + 1536);
        assert_eq!(
            long.attacks[0]
                .iter()
                .map(|(onset, _)| *onset)
                .collect::<Vec<_>>(),
            [0, 6144, 8192]
        );
    }

    #[test]
    fn complete_frozen_rhythm_vocabulary_is_exportable_in_valid_context() {
        let tokenizer: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/tromr/tokenizer_rhythm.json"
        ))
        .unwrap();
        let vocabulary = tokenizer["model"]["vocab"].as_object().unwrap();
        assert_eq!(vocabulary.len(), 260);
        let mut exercised = 0;
        for token in vocabulary.keys() {
            if ["[PAD]", "[BOS]", "[EOS]", "+", "|"].contains(&token.as_str()) {
                continue;
            }
            let examples = if let Some(duration) = token.strip_prefix("note-") {
                let mut values = ["", "#", "##", "b", "bb", "N"]
                    .iter()
                    .map(|lift| format!("note-C4{lift}_{duration}+barline"))
                    .collect::<Vec<_>>();
                values.push(format!("nonote_{duration}+barline"));
                values
            } else if token.starts_with("multirest-") {
                vec![format!("timeSignature-3/4+{token}")]
            } else if token.starts_with("rest-") {
                vec![format!("{token}+barline")]
            } else if token == "barline" {
                vec!["note-C4_quarter+barline".to_owned()]
            } else {
                vec![format!("{token}+note-C4_quarter+barline")]
            };
            for semantic in examples {
                let output = semantic_to_kern(&semantic)
                    .unwrap_or_else(|error| panic!("{semantic}: {error}"));
                assert!(trace(&output).end > 0, "{semantic}");
            }
            exercised += 1;
        }
        assert_eq!(exercised, 255);
    }
}
