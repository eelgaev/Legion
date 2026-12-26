//! The GPU a bench command's kernels are built for. Kernels compiled for one GPU generation have a
//! trap for a body on the others, so a bench that forces them there kills its process with a GPU
//! fault (an Xid 43 in the kernel log): such a command asks here first and ends with a message.

#[cfg(test)]
mod tests;

/// The compute capabilities (`10 * major + minor`) a command's kernels have a body for.
#[derive(Clone, Copy, Debug)]
pub enum Needs {
    /// 7.0.
    V100,
    /// 7.x.
    Cc7,
    /// This one or newer.
    AtLeast(i32),
    /// 12.x.
    Cc12,
}

impl Needs {
    fn met(self, cc: i32) -> bool {
        match self {
            Needs::V100 => cc == 70,
            Needs::Cc7 => cc / 10 == 7,
            Needs::AtLeast(min) => cc >= min,
            Needs::Cc12 => cc / 10 == 12,
        }
    }

    fn name(self) -> String {
        match self {
            Needs::V100 => "a V100 (compute capability 7.0)".into(),
            Needs::Cc7 => "a GPU of compute capability 7.x".into(),
            Needs::AtLeast(min) => {
                format!("a GPU of compute capability {}.{}+", min / 10, min % 10)
            }
            Needs::Cc12 => "a GPU of compute capability 12.x".into(),
        }
    }

    fn check(self, command: &str, cc: Option<i32>) -> anyhow::Result<()> {
        match cc {
            Some(cc) if !self.met(cc) => anyhow::bail!(
                "{command} needs {}; this one is {}.{}",
                self.name(),
                cc / 10,
                cc % 10
            ),
            _ => Ok(()),
        }
    }
}

/// An error where the first GPU (the benches' `CUDA0`) is not one `needs` names. Fine where it
/// cannot be asked: opening the backend says why.
pub fn require(command: &str, needs: Needs) -> anyhow::Result<()> {
    needs.check(command, legion::hw::per_device::compute_capability(0))
}
