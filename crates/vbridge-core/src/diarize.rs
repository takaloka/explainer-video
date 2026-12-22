//! M2 pembeda pembicara: jendela ucapan dari VAD, embedding per jendela,
//! pengelompokan aglomeratif rerata kosinus, lalu giliran bicara berlabel.

use crate::Result;
use crate::transcribe::TranscriptSegment;
use crate::vad::SpeechSpan;

/// Panjang dan langkah jendela embedding (detik).
pub const WINDOW_S: f64 = 1.5;
pub const HOP_S: f64 = 0.75;
/// Rentang ucapan lebih pendek dari ini dilewati.
pub const MIN_WINDOW_S: f64 = 0.5;
/// Kelompok yang total bicaranya di bawah ini digabung ke kelompok terdekat.
pub const MIN_SPEAKER_S: f64 = 1.0;
/// Giliran pembicara sama yang berjarak sekecil ini digabung.
pub const MERGE_GAP_S: f64 = 0.5;

/// Embedding suara satu jendela PCM 16 kHz.
pub trait SpeakerEmbedder: Send + Sync {
    fn embed(&self, pcm16k: &[f32]) -> Result<Vec<f32>>;
    /// Jarak kosinus rerata maksimal agar dua kelompok digabung.
    fn threshold(&self) -> f32;
    /// Id untuk kunci cache: berubah bila hasilnya bisa berubah (model, bahasa,
    /// versi). `None` = hasil mesin ini tidak di-cache.
    fn cache_id(&self) -> Option<String> {
        None
    }
}

/// Embedding tanpa model: rerata MFCC c1..c19 pada frame yang tidak hening.
pub struct MfccEmbedder;

impl SpeakerEmbedder for MfccEmbedder {
    fn cache_id(&self) -> Option<String> {
        Some("mfcc:1".into())
    }

    fn embed(&self, pcm16k: &[f32]) -> Result<Vec<f32>> {
        let scaled: Vec<f32> = pcm16k.iter().map(|v| v * 32768.0).collect();
        let fb = crate::fbank::fbank(&scaled);
        let loud = |f: &[f32; crate::fbank::NUM_MEL]| f.iter().sum::<f32>() / f.len() as f32;
        let top = fb.iter().map(loud).fold(f32::NEG_INFINITY, f32::max);
        // Frame yang jauh lebih pelan dari yang terkeras (jeda, napas) dibuang.
        let kept: Vec<[f32; crate::fbank::NUM_MEL]> = fb
            .iter()
            .filter(|f| loud(f) >= top - 8.0)
            .copied()
            .collect();
        let m = crate::fbank::mfcc(&kept);
        let mut mean = vec![0f32; crate::fbank::NUM_MFCC];
        for c in &m {
            for (a, b) in mean.iter_mut().zip(c) {
                *a += b;
            }
        }
        let n = m.len().max(1) as f32;
        Ok(mean.into_iter().map(|v| v / n).collect())
    }

    /// Dikalibrasi pada suara sintetis flite (kal, slt, awb, rms): 0,30 sampai
    /// 0,35 memisahkan 10 dari 10 kasus; perlu dikalibrasi ulang dengan suara asli.
    fn threshold(&self) -> f32 {
        0.33
    }
}

/// Satu giliran bicara; `speaker` dimulai dari 0 menurut urutan kemunculan.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Turn {
    pub start_s: f64,
    pub end_s: f64,
    pub speaker: usize,
}

/// Label pembicara untuk tampilan: 0 → "S1".
pub fn speaker_id(i: usize) -> String {
    format!("S{}", i + 1)
}

/// Kelompokkan rentang ucapan `spans` menjadi giliran bicara berlabel.
/// `num_speakers` memaksa jumlah pembicara.
pub fn diarize(
    pcm16k: &[f32],
    spans: &[SpeechSpan],
    embedder: &dyn SpeakerEmbedder,
    num_speakers: Option<usize>,
) -> Result<Vec<Turn>> {
    // Jendela: (rentang milik jendela, indeks rentang ucapan, embedding ternormalisasi).
    let mut wins: Vec<((f64, f64), usize, Vec<f32>)> = Vec::new();
    for (si, sp) in spans.iter().enumerate() {
        let len = sp.end_s - sp.start_s;
        if len < MIN_WINDOW_S {
            continue;
        }
        let starts: Vec<f64> = if len <= WINDOW_S {
            vec![sp.start_s]
        } else {
            let n = ((len - WINDOW_S) / HOP_S).ceil() as usize + 1;
            (0..n)
                .map(|k| (sp.start_s + k as f64 * HOP_S).min(sp.end_s - WINDOW_S))
                .collect()
        };
        let win_len = len.min(WINDOW_S);
        let centers: Vec<f64> = starts.iter().map(|s| s + win_len / 2.0).collect();
        for (k, &start) in starts.iter().enumerate() {
            let own_a = if k == 0 {
                sp.start_s
            } else {
                (centers[k - 1] + centers[k]) / 2.0
            };
            let own_b = if k + 1 == starts.len() {
                sp.end_s
            } else {
                (centers[k] + centers[k + 1]) / 2.0
            };
            let a = ((start * 16000.0).round() as usize).min(pcm16k.len());
            let b = (((start + win_len) * 16000.0).round() as usize).min(pcm16k.len());
            if (b - a) as f64 / 16000.0 < MIN_WINDOW_S {
                continue;
            }
            let e = embedder.embed(&pcm16k[a..b])?;
            let norm = e.iter().map(|v| v * v).sum::<f32>().sqrt();
            if !(norm.is_finite() && norm > 0.0) {
                continue;
            }
            wins.push((
                (own_a, own_b),
                si,
                e.into_iter().map(|v| v / norm).collect(),
            ));
        }
    }
    if wins.is_empty() {
        return Ok(Vec::new());
    }

    // Pengelompokan aglomeratif rerata (Lance-Williams).
    let n = wins.len();
    let mut d = vec![vec![0f32; n]; n];
    for i in 0..n {
        for j in i + 1..n {
            let dot: f32 = wins[i].2.iter().zip(&wins[j].2).map(|(a, b)| a * b).sum();
            d[i][j] = 1.0 - dot;
            d[j][i] = d[i][j];
        }
    }
    let mut member: Vec<usize> = (0..n).collect(); // kelompok tiap jendela
    let mut size = vec![1usize; n];
    let mut dur: Vec<f64> = wins.iter().map(|w| w.0.1 - w.0.0).collect();
    let mut active: Vec<usize> = (0..n).collect();
    let closest = |active: &[usize], d: &[Vec<f32>], only: Option<usize>| {
        let mut best: Option<(f32, usize, usize)> = None;
        for (x, &a) in active.iter().enumerate() {
            for &b in &active[x + 1..] {
                if only.is_some_and(|o| a != o && b != o) {
                    continue;
                }
                if best.is_none_or(|bst| d[a][b] < bst.0) {
                    best = Some((d[a][b], a, b));
                }
            }
        }
        best
    };
    let mut merge = |a: usize,
                     b: usize,
                     active: &mut Vec<usize>,
                     d: &mut Vec<Vec<f32>>,
                     size: &mut Vec<usize>,
                     dur: &mut Vec<f64>| {
        for &x in active.iter() {
            if x != a && x != b {
                let v = (size[a] as f32 * d[a][x] + size[b] as f32 * d[b][x])
                    / (size[a] + size[b]) as f32;
                d[a][x] = v;
                d[x][a] = v;
            }
        }
        size[a] += size[b];
        dur[a] += dur[b];
        active.retain(|&x| x != b);
        for m in member.iter_mut() {
            if *m == b {
                *m = a;
            }
        }
    };
    while active.len() > 1 {
        let Some((dist, a, b)) = closest(&active, &d, None) else {
            break;
        };
        let stop = match num_speakers {
            Some(k) => active.len() <= k.max(1),
            None => dist > embedder.threshold(),
        };
        if stop {
            break;
        }
        merge(a, b, &mut active, &mut d, &mut size, &mut dur);
    }
    if num_speakers.is_none() {
        // Kelompok yang terlalu sedikit bicara digabung ke yang terdekat.
        while active.len() > 1 {
            let Some(&small) = active
                .iter()
                .filter(|&&c| dur[c] < MIN_SPEAKER_S)
                .min_by(|&&x, &&y| dur[x].total_cmp(&dur[y]))
            else {
                break;
            };
            let Some((_, a, b)) = closest(&active, &d, Some(small)) else {
                break;
            };
            let (keep, gone) = if a == small { (b, a) } else { (a, b) };
            merge(keep, gone, &mut active, &mut d, &mut size, &mut dur);
        }
    }

    // Label menurut urutan kemunculan, lalu gabung jendela bertetangga.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| wins[x].0.0.total_cmp(&wins[y].0.0));
    let mut label_of: Vec<(usize, usize)> = Vec::new();
    let mut turns: Vec<Turn> = Vec::new();
    let mut last_span: Option<usize> = None;
    for &i in &order {
        let c = member[i];
        let speaker = match label_of.iter().find(|(k, _)| *k == c) {
            Some(&(_, l)) => l,
            None => {
                label_of.push((c, label_of.len()));
                label_of.len() - 1
            }
        };
        let (a, b) = wins[i].0;
        match turns.last_mut() {
            Some(t)
                if t.speaker == speaker
                    && (last_span == Some(wins[i].1) || a - t.end_s <= MERGE_GAP_S) =>
            {
                t.end_s = t.end_s.max(b);
            }
            _ => turns.push(Turn {
                start_s: a,
                end_s: b,
                speaker,
            }),
        }
        last_span = Some(wins[i].1);
    }
    Ok(turns)
}

/// Jumlah pembicara berbeda dalam giliran.
pub fn count_speakers(turns: &[Turn]) -> usize {
    turns.iter().map(|t| t.speaker + 1).max().unwrap_or(0)
}

/// Beri label pembicara ke tiap potongan transkrip menurut tumpang tindih terbesar.
pub fn label_transcript(transcript: &mut [TranscriptSegment], turns: &[Turn]) {
    for seg in transcript {
        let best = turns
            .iter()
            .map(|t| {
                (
                    t.end_s.min(seg.end_s) - t.start_s.max(seg.start_s),
                    t.speaker,
                )
            })
            .filter(|(o, _)| *o > 0.0)
            .max_by(|x, y| x.0.total_cmp(&y.0));
        seg.speaker = best.map(|(_, s)| speaker_id(s));
    }
}

/// Total detik bicara per pembicara, berurutan indeks.
pub fn speech_seconds(turns: &[Turn]) -> Vec<f64> {
    let mut out = vec![0.0; count_speakers(turns)];
    for t in turns {
        out[t.speaker] += t.end_s - t.start_s;
    }
    out
}

/// Pembicara yang bicara di `[start_s, end_s)`, urut kemunculan.
pub fn speakers_in(turns: &[Turn], start_s: f64, end_s: f64) -> Vec<usize> {
    let mut out = Vec::new();
    for t in turns {
        if t.start_s < end_s && t.end_s > start_s && !out.contains(&t.speaker) {
            out.push(t.speaker);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Embedding palsu: tanda rerata PCM jendela.
    struct SignEmbedder;
    impl SpeakerEmbedder for SignEmbedder {
        fn embed(&self, pcm: &[f32]) -> Result<Vec<f32>> {
            let m = pcm.iter().sum::<f32>() / pcm.len().max(1) as f32;
            Ok(if m >= 0.0 {
                vec![1.0, 0.1]
            } else {
                vec![0.1, 1.0]
            })
        }
        fn threshold(&self) -> f32 {
            0.3
        }
    }

    fn pcm(parts: &[(f32, f64)]) -> Vec<f32> {
        parts
            .iter()
            .flat_map(|(v, s)| std::iter::repeat_n(*v, (s * 16000.0) as usize))
            .collect()
    }

    fn span(a: f64, b: f64) -> SpeechSpan {
        SpeechSpan {
            start_s: a,
            end_s: b,
        }
    }

    #[test]
    fn labels_follow_first_appearance() {
        // 0-3 s suara "negatif", 3-6 s "positif", 6-9 s negatif lagi.
        let p = pcm(&[(-1.0, 3.0), (1.0, 3.0), (-1.0, 3.0)]);
        let turns = diarize(&p, &[span(0.0, 9.0)], &SignEmbedder, None).unwrap();
        assert_eq!(count_speakers(&turns), 2);
        assert_eq!(turns.first().unwrap().speaker, 0);
        let at = |t: f64| {
            turns
                .iter()
                .find(|x| x.start_s <= t && t < x.end_s)
                .unwrap()
                .speaker
        };
        assert_eq!((at(1.0), at(4.5), at(8.0)), (0, 1, 0));
        // Batas giliran dekat 3 s dan 6 s.
        let b: Vec<f64> = turns.iter().skip(1).map(|t| t.start_s).collect();
        assert!(
            b.len() == 2 && (b[0] - 3.0).abs() <= 0.8 && (b[1] - 6.0).abs() <= 0.8,
            "{turns:?}"
        );
        // Seluruh rentang ucapan tertutup tanpa celah.
        assert_eq!(turns.first().unwrap().start_s, 0.0);
        assert_eq!(turns.last().unwrap().end_s, 9.0);
    }

    #[test]
    fn num_speakers_forces_count() {
        let p = pcm(&[(1.0, 6.0)]);
        let one = diarize(&p, &[span(0.0, 6.0)], &SignEmbedder, None).unwrap();
        assert_eq!(count_speakers(&one), 1);
        let p2 = pcm(&[(1.0, 3.0), (-1.0, 3.0)]);
        let forced = diarize(&p2, &[span(0.0, 6.0)], &SignEmbedder, Some(1)).unwrap();
        assert_eq!(count_speakers(&forced), 1);
    }

    #[test]
    fn tiny_cluster_is_merged() {
        // Hanya 0,75 s suara lain: terlalu sedikit untuk pembicara sendiri.
        let p = pcm(&[(1.0, 4.0), (-1.0, 0.75), (1.0, 4.0)]);
        let turns = diarize(&p, &[span(0.0, 8.75)], &SignEmbedder, None).unwrap();
        assert_eq!(count_speakers(&turns), 1, "{turns:?}");
    }

    #[test]
    fn short_spans_are_skipped_and_no_speech_means_no_turns() {
        let p = pcm(&[(1.0, 2.0)]);
        assert!(diarize(&p, &[], &SignEmbedder, None).unwrap().is_empty());
        assert!(
            diarize(&p, &[span(0.0, 0.3)], &SignEmbedder, None)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn transcript_gets_label_of_largest_overlap() {
        let turns = [
            Turn {
                start_s: 0.0,
                end_s: 3.0,
                speaker: 0,
            },
            Turn {
                start_s: 3.0,
                end_s: 6.0,
                speaker: 1,
            },
        ];
        let seg = |a: f64, b: f64| TranscriptSegment {
            start_s: a,
            end_s: b,
            speaker: None,
            text: "x".into(),
        };
        let mut t = vec![seg(0.5, 2.0), seg(2.5, 5.5), seg(7.0, 8.0)];
        label_transcript(&mut t, &turns);
        let got: Vec<Option<&str>> = t.iter().map(|s| s.speaker.as_deref()).collect();
        assert_eq!(got, vec![Some("S1"), Some("S2"), None]);
    }

    #[test]
    fn seconds_and_speakers_in_window() {
        let turns = [
            Turn {
                start_s: 0.0,
                end_s: 3.0,
                speaker: 0,
            },
            Turn {
                start_s: 3.0,
                end_s: 4.0,
                speaker: 1,
            },
            Turn {
                start_s: 5.0,
                end_s: 7.0,
                speaker: 0,
            },
        ];
        assert_eq!(speech_seconds(&turns), vec![5.0, 1.0]);
        assert_eq!(speakers_in(&turns, 2.5, 6.0), vec![0, 1]);
        assert_eq!(speakers_in(&turns, 3.5, 5.0), vec![1]);
        assert!(speakers_in(&turns, 4.0, 5.0).is_empty());
    }
}
