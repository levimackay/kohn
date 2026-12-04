//! Transparent reading and decompression for plain, gzip (`.gz`), and zstd (`.zst`) logs.

use std::fs::File;
use std::io::{BufRead, BufReader, Cursor, Read};
use std::path::Path;

use flate2::read::MultiGzDecoder;

use crate::model::{KohnError, Result};

const GZIP_MAGIC: [u8; 2] = [0x1f, 0x8b];
const ZSTD_MAGIC: [u8; 4] = [0x28, 0xb5, 0x2f, 0xfd];

/// Detected compression wrapper based on file magic bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Compression {
    None,
    Gzip,
    Zstd,
}

/// Detect compression format from the first 4 bytes of a buffer.
#[inline]
pub fn detect_compression(head: &[u8]) -> Compression {
    if head.len() >= 2 && head[..2] == GZIP_MAGIC {
        Compression::Gzip
    } else if head.len() >= 4 && head[..4] == ZSTD_MAGIC {
        Compression::Zstd
    } else {
        Compression::None
    }
}

/// Read an entire file into memory, transparently decompressing gzip or zstd if detected.
pub fn read_decompressed_bytes(path: &Path) -> Result<Vec<u8>> {
    let raw = std::fs::read(path)?;
    decompress_if_needed(raw)
}

/// Decompress `raw` in memory if it starts with gzip or zstd magic bytes; otherwise return as-is.
pub fn decompress_if_needed(raw: Vec<u8>) -> Result<Vec<u8>> {
    match detect_compression(&raw) {
        Compression::None => Ok(raw),
        Compression::Gzip => {
            let mut dec = MultiGzDecoder::new(Cursor::new(raw));
            let mut out = Vec::new();
            dec.read_to_end(&mut out).map_err(|e| {
                KohnError::Io(std::io::Error::new(
                    e.kind(),
                    format!("gzip decode failed: {e}"),
                ))
            })?;
            Ok(out)
        }
        Compression::Zstd => {
            let mut dec = zstd::stream::read::Decoder::new(Cursor::new(raw)).map_err(|e| {
                KohnError::Io(std::io::Error::new(
                    e.kind(),
                    format!("zstd decode failed: {e}"),
                ))
            })?;
            let mut out = Vec::new();
            dec.read_to_end(&mut out).map_err(|e| {
                KohnError::Io(std::io::Error::new(
                    e.kind(),
                    format!("zstd decode failed: {e}"),
                ))
            })?;
            Ok(out)
        }
    }
}

/// Open a buffered streaming reader that transparently decompresses gzip or zstd files.
pub fn open_decompressed_reader(path: &Path) -> Result<Box<dyn BufRead + Send>> {
    let mut file = File::open(path)?;
    let mut head = [0u8; 4];
    let mut n = 0usize;
    while n < head.len() {
        let read_now = file.read(&mut head[n..])?;
        if read_now == 0 {
            break;
        }
        n += read_now;
    }
    let comp = detect_compression(&head[..n]);
    let chained = Cursor::new(head[..n].to_vec()).chain(file);

    match comp {
        Compression::None => Ok(Box::new(BufReader::with_capacity(64 * 1024, chained))),
        Compression::Gzip => Ok(Box::new(BufReader::with_capacity(
            64 * 1024,
            MultiGzDecoder::new(chained),
        ))),
        Compression::Zstd => {
            let dec = zstd::stream::read::Decoder::new(chained).map_err(|e| {
                KohnError::Io(std::io::Error::new(
                    e.kind(),
                    format!("zstd decode failed: {e}"),
                ))
            })?;
            Ok(Box::new(BufReader::with_capacity(64 * 1024, dec)))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression as GzLevel;
    use std::io::Write;

    #[test]
    fn transparently_decompresses_plain_gzip_and_zstd() {
        let payload = b" Entering Gaussian System\n Normal termination of Gaussian 16.\n";
        assert_eq!(decompress_if_needed(payload.to_vec()).unwrap(), payload);

        // Gzip
        let mut gz = GzEncoder::new(Vec::new(), GzLevel::fast());
        gz.write_all(payload).unwrap();
        let gz_bytes = gz.finish().unwrap();
        assert_eq!(detect_compression(&gz_bytes), Compression::Gzip);
        assert_eq!(decompress_if_needed(gz_bytes).unwrap(), payload);

        // Zstd
        let zst_bytes = zstd::stream::encode_all(Cursor::new(payload), 1).unwrap();
        assert_eq!(detect_compression(&zst_bytes), Compression::Zstd);
        assert_eq!(decompress_if_needed(zst_bytes).unwrap(), payload);
    }
}
