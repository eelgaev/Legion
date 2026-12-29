//! A cheap hasher for maps and sets of tensors by address: the passes over a step graph built
//! for a new prompt length look up every node several times.

/// A hasher for tensor addresses: one multiply, the well-mixed high bits rotated down
/// (rustc-hash's FxHasher, MIT/Apache-2.0: its multiply-and-rotate finish). The default
/// SipHash cost most of the pass's ~0.7 ms on a step graph of ~4,700 nodes.
#[derive(Default)]
pub(crate) struct AddrHasher(u64);

impl std::hash::Hasher for AddrHasher {
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(ADDR_K);
        }
    }

    fn write_usize(&mut self, x: usize) {
        self.0 = (self.0 ^ x as u64).wrapping_mul(ADDR_K);
    }

    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0 ^ x).wrapping_mul(ADDR_K);
    }

    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }
}

/// rustc-hash's multiplier.
const ADDR_K: u64 = 0xf135_7aea_2e62_a9c5;

/// [`AddrHasher`]'s builder, for maps and sets of tensors by address.
pub(crate) type AddrBuild = std::hash::BuildHasherDefault<AddrHasher>;
