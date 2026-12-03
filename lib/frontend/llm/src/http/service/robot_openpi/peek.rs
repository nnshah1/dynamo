// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Read one top-level field of a MessagePack map without decoding the rest.
//!
//! OpenPI frames are MessagePack maps that can hold megabytes of image data.
//! The route relays them as bytes. To read a single small field (a deadline on
//! an observation, an error code on a reply) it walks the top-level keys and
//! steps over every other value by its length prefix, copying nothing.

/// A scalar field of a frame.
#[derive(Debug, PartialEq)]
pub(super) enum Field<'a> {
    Number(f64),
    Str(&'a str),
}

/// Most values stepped over before giving up, so a frame built of many tiny
/// values cannot hold the request path.
const MAX_VALUES: usize = 4096;
const MAX_DEPTH: usize = 16;

/// The value of `key` in the top-level map of `frame`, if the frame is a map,
/// has that key as a string, and the value is a number or a string.
pub(super) fn top_level_field<'a>(frame: &'a [u8], key: &str) -> Option<Field<'a>> {
    let mut cursor = Cursor {
        bytes: frame,
        budget: MAX_VALUES,
    };
    let entries = match cursor.byte()? {
        marker @ 0x80..=0x8f => usize::from(marker & 0x0f),
        0xde => cursor.len(2)?,
        0xdf => cursor.len(4)?,
        _ => return None,
    };
    for _ in 0..entries {
        if cursor.string()? == Some(key.as_bytes()) {
            return cursor.scalar();
        }
        cursor.skip(0)?;
    }
    None
}

struct Cursor<'a> {
    bytes: &'a [u8],
    budget: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.bytes.split_at_checked(n)?;
        self.bytes = tail;
        Some(head)
    }

    fn byte(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }

    /// A big-endian unsigned length of `width` bytes.
    fn len(&mut self, width: usize) -> Option<usize> {
        let bytes = self.take(width)?;
        Some(bytes.iter().fold(0usize, |n, b| (n << 8) | usize::from(*b)))
    }

    /// Consume one value used as a map key. `Some(Some(bytes))` if it is a
    /// string, `Some(None)` for any other key type.
    fn string(&mut self) -> Option<Option<&'a [u8]>> {
        let len = match *self.bytes.first()? {
            marker @ 0xa0..=0xbf => {
                self.byte();
                usize::from(marker & 0x1f)
            }
            0xd9 => {
                self.byte();
                self.len(1)?
            }
            0xda => {
                self.byte();
                self.len(2)?
            }
            0xdb => {
                self.byte();
                self.len(4)?
            }
            _ => {
                self.skip(0)?;
                return Some(None);
            }
        };
        self.take(len).map(Some)
    }

    fn scalar(&mut self) -> Option<Field<'a>> {
        let marker = *self.bytes.first()?;
        if matches!(marker, 0xa0..=0xbf | 0xd9..=0xdb) {
            return std::str::from_utf8(self.string()??).ok().map(Field::Str);
        }
        self.byte();
        let be = |cursor: &mut Self, n: usize| cursor.take(n);
        let number = match marker {
            0x00..=0x7f => f64::from(marker),
            0xe0..=0xff => f64::from(marker as i8),
            0xcc => f64::from(be(self, 1)?[0]),
            0xcd => f64::from(u16::from_be_bytes(be(self, 2)?.try_into().ok()?)),
            0xce => f64::from(u32::from_be_bytes(be(self, 4)?.try_into().ok()?)),
            0xcf => u64::from_be_bytes(be(self, 8)?.try_into().ok()?) as f64,
            0xd0 => f64::from(be(self, 1)?[0] as i8),
            0xd1 => f64::from(i16::from_be_bytes(be(self, 2)?.try_into().ok()?)),
            0xd2 => f64::from(i32::from_be_bytes(be(self, 4)?.try_into().ok()?)),
            0xd3 => i64::from_be_bytes(be(self, 8)?.try_into().ok()?) as f64,
            0xca => f64::from(f32::from_be_bytes(be(self, 4)?.try_into().ok()?)),
            0xcb => f64::from_be_bytes(be(self, 8)?.try_into().ok()?),
            _ => return None,
        };
        Some(Field::Number(number))
    }

    /// Step over one value of any type.
    fn skip(&mut self, depth: usize) -> Option<()> {
        self.budget = self.budget.checked_sub(1)?;
        let marker = self.byte()?;
        let (bytes, children) = match marker {
            0x00..=0x7f | 0xe0..=0xff | 0xc0 | 0xc2 | 0xc3 => (0, 0),
            0x80..=0x8f => (0, 2 * usize::from(marker & 0x0f)),
            0x90..=0x9f => (0, usize::from(marker & 0x0f)),
            0xa0..=0xbf => (usize::from(marker & 0x1f), 0),
            0xc4 | 0xd9 => (self.len(1)?, 0),
            0xc5 | 0xda => (self.len(2)?, 0),
            0xc6 | 0xdb => (self.len(4)?, 0),
            0xc7 => (self.len(1)?.checked_add(1)?, 0),
            0xc8 => (self.len(2)?.checked_add(1)?, 0),
            0xc9 => (self.len(4)?.checked_add(1)?, 0),
            0xcc | 0xd0 => (1, 0),
            0xcd | 0xd1 | 0xd4 => (2, 0),
            0xd5 => (3, 0),
            0xca | 0xce | 0xd2 => (4, 0),
            0xd6 => (5, 0),
            0xcb | 0xcf | 0xd3 => (8, 0),
            0xd7 => (9, 0),
            0xd8 => (17, 0),
            0xdc => (0, self.len(2)?),
            0xdd => (0, self.len(4)?),
            0xde => (0, self.len(2)?.checked_mul(2)?),
            0xdf => (0, self.len(4)?.checked_mul(2)?),
            // 0xc1 is never used.
            _ => return None,
        };
        self.take(bytes)?;
        if children > 0 && depth >= MAX_DEPTH {
            return None;
        }
        for _ in 0..children {
            self.skip(depth + 1)?;
        }
        Some(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `{"observation/image": {b"__ndarray__": true, b"data": <bin>, b"shape": [2, 2]},
    ///   "state": [1.5, 2], <key>: <value>, "prompt": "go"}`
    fn observation(key: &str, value: &[u8]) -> Vec<u8> {
        let mut frame = vec![0x84];
        let text = |frame: &mut Vec<u8>, s: &str| {
            frame.extend([0xd9, s.len() as u8]);
            frame.extend(s.as_bytes());
        };
        let bin = |frame: &mut Vec<u8>, b: &[u8]| {
            frame.extend([0xc4, b.len() as u8]);
            frame.extend(b);
        };
        text(&mut frame, "observation/image");
        frame.push(0x83);
        bin(&mut frame, b"__ndarray__");
        frame.push(0xc3);
        bin(&mut frame, b"data");
        frame.extend([0xc6, 0, 0, 1, 0]);
        frame.extend([7u8; 256]);
        bin(&mut frame, b"shape");
        frame.extend([0x92, 2, 2]);
        text(&mut frame, "state");
        frame.extend([0x92, 0xcb]);
        frame.extend(1.5f64.to_be_bytes());
        frame.push(2);
        text(&mut frame, key);
        frame.extend(value);
        text(&mut frame, "prompt");
        frame.extend([0xa2, b'g', b'o']);
        frame
    }

    #[test]
    fn reads_a_field_that_follows_nested_and_binary_values() {
        let mut float = vec![0xcb];
        float.extend(412.5f64.to_be_bytes());
        for (value, expected) in [
            (float, Field::Number(412.5)),
            (vec![0xcd, 0x01, 0xf4], Field::Number(500.0)),
            (vec![0x7f], Field::Number(127.0)),
            (vec![0xff], Field::Number(-1.0)),
            (vec![0xa2, b'o', b'k'], Field::Str("ok")),
        ] {
            let frame = observation("deadline", &value);
            assert_eq!(top_level_field(&frame, "deadline"), Some(expected));
            assert_eq!(top_level_field(&frame, "prompt"), Some(Field::Str("go")));
        }
    }

    #[test]
    fn a_missing_field_a_non_scalar_or_a_broken_frame_is_none() {
        let frame = observation("deadline", &[0x01]);
        assert_eq!(top_level_field(&frame, "absent"), None);
        // A nested key is not a top-level field; an array is not a scalar.
        assert_eq!(top_level_field(&frame, "shape"), None);
        assert_eq!(top_level_field(&frame, "state"), None);
        // Not a map, empty, and truncated at every length.
        assert_eq!(top_level_field(b"handshake", "deadline"), None);
        assert_eq!(top_level_field(b"", "deadline"), None);
        for end in 0..frame.len() {
            assert_eq!(top_level_field(&frame[..end], "prompt"), None);
        }
    }

    #[test]
    fn deep_or_very_wide_frames_are_given_up_on() {
        // {"a": [[[...]]], "deadline": 1} nested past the depth limit.
        let mut deep = vec![0x82, 0xa1, b'a'];
        deep.extend(std::iter::repeat_n(0x91, MAX_DEPTH + 2));
        deep.extend([0x01, 0xa8]);
        deep.extend(b"deadline");
        deep.push(0x01);
        assert_eq!(top_level_field(&deep, "deadline"), None);

        // {"a": [0; 5000], "deadline": 1} costs more values than the budget.
        let mut wide = vec![0x82, 0xa1, b'a', 0xdc, 0x13, 0x88];
        wide.extend(std::iter::repeat_n(0x00, 5000));
        wide.push(0xa8);
        wide.extend(b"deadline");
        wide.push(0x01);
        assert_eq!(top_level_field(&wide, "deadline"), None);
    }
}
