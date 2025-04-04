mod basic;
use basic::BasicTokenizer;

use std::env;
use std::fs;
use std::io::{self, Read};
use std::path::Path;

fn main() {
    if let Err(e) = real_main() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn real_main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = env::args().skip(1); // skip program name
    let Some(cmd) = args.next() else {
        print_usage();
        std::process::exit(1);
    };

    match cmd.as_str() {
        "train" => {
            // train <VOCAB_SIZE> <TEXT_OR_PATH> <OUT_MODEL.json>
            let vocab_size: usize = args
                .next()
                .ok_or("missing VOCAB_SIZE")?
                .parse()
                .map_err(|_| "VOCAB_SIZE must be a positive integer")?;
            let text_arg = args.next().ok_or("missing TEXT_OR_PATH")?;
            let out_path = args.next().ok_or("missing OUT_MODEL.json")?;

            let text = read_text_arg(&text_arg)?;
            let mut tok = BasicTokenizer::new();
            tok.train(&text, vocab_size)?;
            tok.save(out_path)?;
            eprintln!(
                "trained: vocab_size={} (actual={}), model saved.",
                vocab_size,
                tok.vocab_size()
            );
        }

        "encode" => {
            // encode <MODEL.json> <TEXT_OR_PATH>
            let model_path = args.next().ok_or("missing MODEL.json")?;
            let text_arg = args.next().ok_or("missing TEXT_OR_PATH")?;

            let tok = BasicTokenizer::load(model_path)?;
            let text = read_text_arg(&text_arg)?;
            let ids = tok.encode(&text)?;
            // print as CSV to stdout
            print_ids_csv(&ids);
        }

        "decode" => {
            // decode <MODEL.json> <IDS>
            // where IDS is comma or space separated, or "-" to read from stdin
            let model_path = args.next().ok_or("missing MODEL.json")?;
            let ids_arg = args.next().ok_or("missing IDS")?;

            let tok = BasicTokenizer::load(model_path)?;
            let ids = if ids_arg == "-" {
                let from_stdin = read_stdin_to_string()?;
                parse_ids(&from_stdin)?
            } else {
                parse_ids(&ids_arg)?
            };
            let text = tok.decode(&ids)?;
            println!("{text}");
        }

        _ => {
            eprintln!("unknown command: {cmd}");
            print_usage();
            std::process::exit(1);
        }
    }

    Ok(())
}

fn print_usage() {
    eprintln!(
        "\
Usage:
  bpe train  <VOCAB_SIZE> <TEXT_OR_PATH> <OUT_MODEL.json>
  bpe encode <MODEL.json>  <TEXT_OR_PATH>
  bpe decode <MODEL.json>  <IDS>

Notes:
  - <TEXT_OR_PATH>: pass a string, a file path, or '-' to read from stdin.
  - <IDS>: comma/space-separated list of integer token IDs, or '-' for stdin.
Examples:
  bpe train  300 corpus.txt model.json
  bpe encode model.json 'banana bandana'
  echo '98,257,300' | bpe decode model.json -"
    );
}

fn read_text_arg(arg: &str) -> Result<String, Box<dyn std::error::Error>> {
    if arg == "-" {
        return read_stdin_to_string().map_err(Into::into);
    }
    let path = Path::new(arg);
    if path.exists() && path.is_file() {
        Ok(fs::read_to_string(path)?)
    } else {
        Ok(arg.to_string()) // treat as raw text
    }
}

fn read_stdin_to_string() -> io::Result<String> {
    let mut buf = String::new();
    io::stdin().read_to_string(&mut buf)?;
    Ok(buf)
}

fn parse_ids(s: &str) -> Result<Vec<u32>, Box<dyn std::error::Error>> {
    let mut ids = Vec::new();
    for part in s.split(|c: char| c == ',' || c.is_whitespace()) {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let id: u32 = p.parse().map_err(|_| format!("invalid id '{p}'"))?;
        ids.push(id);
    }
    if ids.is_empty() {
        return Err("no IDs provided".into());
    }
    Ok(ids)
}

fn print_ids_csv(ids: &[u32]) {
    let mut first = true;
    for id in ids {
        if !first {
            print!(",");
        }
        print!("{id}");
        first = false;
    }
    println!();
}
