//! Low-allocation byte-oriented line scanning and Fortran numeric parsing helpers.

use std::io::{self, BufRead};

use memchr::memmem;

/// Streaming line reader that reuses a single `Vec<u8>` buffer across all lines.
pub struct LineScanner<R> {
    reader: R,
    buf: Vec<u8>,
    line_num: usize,
}

impl<R: BufRead> LineScanner<R> {
    pub fn new(reader: R) -> Self {
        Self {
            reader,
            buf: Vec::with_capacity(256),
            line_num: 0,
        }
    }

    /// Read the next line into the internal buffer, stripping trailing `\n` / `\r\n`.
    /// Returns `Ok(None)` at EOF.
    pub fn next_line(&mut self) -> io::Result<Option<&[u8]>> {
        self.buf.clear();
        let n = self.reader.read_until(b'\n', &mut self.buf)?;
        if n == 0 {
            return Ok(None);
        }
        self.line_num += 1;
        if self.buf.ends_with(b"\n") {
            self.buf.pop();
            if self.buf.ends_with(b"\r") {
                self.buf.pop();
            }
        }
        Ok(Some(&self.buf))
    }

    /// Current 1-based line number of the last read line.
    #[inline]
    pub fn line_number(&self) -> usize {
        self.line_num
    }
}

/// Fast substring search on raw ASCII bytes using `memchr::memmem`.
#[inline]
pub fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    memmem::find(haystack, needle).is_some()
}

/// Find the byte offset of `needle` in `haystack`.
#[inline]
pub fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    memmem::find(haystack, needle)
}

/// Trim leading and trailing ASCII whitespace.
#[inline]
pub fn trim_ascii(mut bytes: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = bytes.split_first() {
        if first.is_ascii_whitespace() {
            bytes = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = bytes.split_last() {
        if last.is_ascii_whitespace() {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

/// Iterate over ASCII-whitespace-delimited tokens without UTF-8 validation.
#[inline]
pub fn split_ws(bytes: &[u8]) -> impl Iterator<Item = &[u8]> {
    bytes
        .split(|b| b.is_ascii_whitespace())
        .filter(|tok| !tok.is_empty())
}

/// Parse an ASCII `i32` from trimmed bytes.
#[inline]
pub fn parse_i32(bytes: &[u8]) -> Option<i32> {
    let trimmed = trim_ascii(bytes);
    let s = std::str::from_utf8(trimmed).ok()?;
    s.parse::<i32>().ok()
}

/// Parse an ASCII `usize` from trimmed bytes.
#[inline]
pub fn parse_usize(bytes: &[u8]) -> Option<usize> {
    let trimmed = trim_ascii(bytes);
    let s = std::str::from_utf8(trimmed).ok()?;
    s.parse::<usize>().ok()
}

/// Parse a floating-point number including Fortran `D`/`d` scientific notation
/// (e.g. `-0.1234567890D+02`) using `fast-float2` without heap allocation.
pub fn parse_fortran_f64(bytes: &[u8]) -> Option<f64> {
    let trimmed = trim_ascii(bytes);
    if trimmed.is_empty() {
        return None;
    }

    // Fast path: standard ASCII float with no Fortran D/d exponent.
    if !trimmed.contains(&b'D') && !trimmed.contains(&b'd') {
        let val: f64 = fast_float2::parse(trimmed).ok()?;
        return val.is_finite().then_some(val);
    }

    if trimmed.len() > 64 {
        return None;
    }
    let mut stack_buf = [0u8; 64];
    for (dst, &src) in stack_buf.iter_mut().zip(trimmed.iter()) {
        *dst = if src == b'D' || src == b'd' {
            b'E'
        } else {
            src
        };
    }
    let val: f64 = fast_float2::parse(&stack_buf[..trimmed.len()]).ok()?;
    val.is_finite().then_some(val)
}

/// Parse Gaussian fixed-width float lines where negative values can abut without spaces,
/// such as `-100.12345-100.23456` or overflow markers `********************-180.91354`.
pub fn parse_merged_floats(bytes: &[u8], out: &mut Vec<f64>) -> usize {
    let mut count = 0usize;
    for mut tok in split_ws(bytes) {
        // Handle leading Fortran overflow stars (each 10-char field of '*' is one NaN).
        let star_len = tok.iter().take_while(|&&b| b == b'*').count();
        if star_len > 0 {
            let n_nan = star_len.div_ceil(10);
            for _ in 0..n_nan {
                out.push(f64::NAN);
                count += 1;
            }
            tok = &tok[star_len..];
            if tok.is_empty() {
                continue;
            }
        }
        if let Some(v) = parse_fortran_f64(tok) {
            out.push(v);
            count += 1;
            continue;
        }

        // Split on '-' or '+' that are not exponent signs (preceded by e/E/d/D).
        let mut start = 0usize;
        for i in 1..tok.len() {
            let b = tok[i];
            if b == b'-' || b == b'+' {
                let prev = tok[i - 1];
                if !matches!(prev, b'e' | b'E' | b'd' | b'D') {
                    if let Some(v) = parse_fortran_f64(&tok[start..i]) {
                        out.push(v);
                        count += 1;
                    }
                    start = i;
                }
            }
        }
        if start < tok.len() {
            if let Some(v) = parse_fortran_f64(&tok[start..]) {
                out.push(v);
                count += 1;
            }
        }
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fortran_floats_parse_cleanly() {
        assert_eq!(parse_fortran_f64(b" -76.3847291 "), Some(-76.3847291));
        assert!((parse_fortran_f64(b"-0.7641234567D+02").unwrap() - (-76.41234567)).abs() < 1e-10);
        assert!((parse_fortran_f64(b"1.25d-04").unwrap() - 1.25e-4).abs() < 1e-12);
        assert_eq!(parse_fortran_f64(b"NaN"), None);
    }

    #[test]
    fn merged_negative_mo_columns_split() {
        let mut vals = Vec::new();
        let n = parse_merged_floats(b"-102.34567-100.12345 -10.50000 1.25D-02", &mut vals);
        assert_eq!(n, 4);
        assert!((vals[0] - (-102.34567)).abs() < 1e-9);
        assert!((vals[1] - (-100.12345)).abs() < 1e-9);
        assert!((vals[2] - (-10.5)).abs() < 1e-9);
        assert!((vals[3] - 0.0125).abs() < 1e-12);
    }

    #[test]
    fn scanner_handles_crlf_and_eof() {
        let input = b"line one\r\nline two\nline three";
        let mut sc = LineScanner::new(&input[..]);
        assert_eq!(sc.next_line().unwrap(), Some(&b"line one"[..]));
        assert_eq!(sc.line_number(), 1);
        assert_eq!(sc.next_line().unwrap(), Some(&b"line two"[..]));
        assert_eq!(sc.next_line().unwrap(), Some(&b"line three"[..]));
        assert_eq!(sc.next_line().unwrap(), None);
    }
}
