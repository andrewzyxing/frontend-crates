use dynamo_multimodal::audio::decode::{DecodeLimits, decode_wav_pcm16};
use dynamo_multimodal::models::qwen3_asr::{Qwen3AsrProcessor, Qwen3AsrSpec};
use dynamo_multimodal::processor::{MmFamilyProcessor, ProcessedItem, TensorData};
use std::{env, fs, hint::black_box, path::Path, time::Instant};

fn main() {
    let args: Vec<_> = env::args().collect();
    let wav = fs::read(&args[2]).unwrap();
    let processor = Qwen3AsrProcessor::new(Qwen3AsrSpec {
        audio_token_id: 2,
        audio_start_id: 1,
        audio_end_id: 3,
    })
    .unwrap();
    let process = || {
        let pcm = decode_wav_pcm16(black_box(&wav), &DecodeLimits::default()).unwrap();
        processor.process_item(&pcm).unwrap()
    };
    if args[1] == "measure" {
        for _ in 0..2 {
            drop(black_box(process()));
        }
        for _ in 0..5 {
            let start = Instant::now();
            let item = black_box(process());
            let elapsed = start.elapsed();
            drop(item);
            println!("{}", elapsed.as_nanos());
        }
    } else {
        assert_eq!(args[1], "dump");
        dump(process(), Path::new(&args[3]));
    }
}

fn dump(item: ProcessedItem, prefix: &Path) {
    assert_eq!(item.feature.shape, [1, 128, 3000]);
    let TensorData::F32(values) = item.feature.data else {
        panic!("expected f32 features");
    };
    assert_eq!(values.len(), 128 * 3000);
    let [(name, mask)] = item.aux.as_slice() else {
        panic!("expected one auxiliary tensor");
    };
    assert_eq!(name, "feature_attention_mask");
    assert_eq!(mask.shape, [1, 3000]);
    let TensorData::I64(mask) = &mask.data else {
        panic!("expected i64 mask");
    };
    assert_eq!(mask.len(), 3000);
    let features: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let mask: Vec<u8> = mask.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(prefix.with_extension("f32le"), features).unwrap();
    fs::write(prefix.with_extension("mask"), mask).unwrap();
    println!("{}", item.feature_token_count);
}
