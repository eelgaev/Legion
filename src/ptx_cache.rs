//! Legion's own store of compiled PTX kernels (`--graph-fuse-cache`, #1446): the driver
//! compiles a kernel once (`cuLinkCreate`, `cuLinkComplete`), the finished cubin is saved, and
//! the next start loads it without compiling. The driver's own cache is not relied on: a
//! service without a home directory or a container may not have one that lasts.
//!
//! One file per kernel, named by a hash of its key (compute capability, driver version, link
//! options, PTX text). The file holds the whole key too, and a checksum, so a damaged,
//! outdated or foreign file is never loaded: it is compiled again and replaced. A file is
//! written beside its place and renamed, so two servers starting together both succeed.
//!
//! The files are code that Legion loads on the GPU: the directory is made for its owner alone
//! (0700, files 0600), and one that belongs to somebody else or that others may write is not
//! used. It is kept under [`MOST_BYTES`]: past that, the files unused for longest go.

use std::ffi::OsString;
use std::fs;
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::SystemTime;

#[cfg(test)]
mod tests;

/// Most bytes of kernels kept (a kernel is 5-40 KB).
pub const MOST_BYTES: u64 = 64 << 20;

const MAGIC: &[u8; 8] = b"LGNPTX01";
const EXTENSION: &str = "cubin";

static DIR: Mutex<Option<PathBuf>> = Mutex::new(None);
static HITS: AtomicUsize = AtomicUsize::new(0);
static COMPILED: AtomicUsize = AtomicUsize::new(0);

/// Kernels loaded from the store and compiled so far.
pub fn counts() -> (usize, usize) {
    (
        HITS.load(Ordering::Relaxed),
        COMPILED.load(Ordering::Relaxed),
    )
}

/// Where kernels go when the command line does not say: the cache directory systemd gives a
/// unit with `CacheDirectory=`, the user's cache directory, or, without a home directory,
/// `/var/cache/legion` for root and the account's home from the password file for others.
pub fn default_dir() -> Option<PathBuf> {
    let path = |v: Option<OsString>| v.filter(|v| !v.is_empty()).map(PathBuf::from);
    // SAFETY: a plain query.
    let root = unsafe { libc::geteuid() } == 0;
    default_from(
        path(std::env::var_os("CACHE_DIRECTORY")),
        path(std::env::var_os("XDG_CACHE_HOME")),
        path(std::env::var_os("HOME")),
        root,
        account_home(),
    )
}

fn default_from(
    service: Option<PathBuf>,
    cache: Option<PathBuf>,
    home: Option<PathBuf>,
    root: bool,
    account: Option<PathBuf>,
) -> Option<PathBuf> {
    // systemd lists several directories with colons: the first.
    let service = service.and_then(|s| {
        let first = s.to_str()?.split(':').next()?.to_string();
        (!first.is_empty()).then(|| PathBuf::from(first))
    });
    let user = |h: PathBuf| h.join(".cache/legion");
    let at = match (service, cache, home) {
        (Some(s), ..) => s,
        (_, Some(c), _) => c.join("legion"),
        (_, _, Some(h)) => user(h),
        _ if root => PathBuf::from("/var/cache/legion"),
        _ => user(account?),
    };
    at.is_absolute().then(|| at.join("kernels"))
}

/// The home directory the password file has for this account.
fn account_home() -> Option<PathBuf> {
    let text = fs::read_to_string("/etc/passwd").ok()?;
    // SAFETY: a plain query.
    let me = unsafe { libc::geteuid() }.to_string();
    let line = text.lines().find(|l| l.split(':').nth(2) == Some(&me))?;
    line.split(':')
        .nth(5)
        .filter(|h| h.len() > 1)
        .map(PathBuf::from)
}

/// Uses `dir` from now on (`None`: no store). One warning, and no store, where it cannot be
/// made or is not this user's alone; one that can be read but not written still serves.
pub fn set_dir(dir: Option<PathBuf>) {
    let kept = dir.and_then(|d| match ready(&d) {
        Ok(()) => Some(d),
        Err(e) => {
            tracing::warn!("compiled kernels are not kept: {}: {e}", d.display());
            None
        }
    });
    *DIR.lock().unwrap_or_else(|e| e.into_inner()) = kept;
}

fn ready(dir: &Path) -> Result<(), String> {
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)
        .map_err(|e| e.to_string())?;
    let m = fs::metadata(dir).map_err(|e| e.to_string())?;
    // SAFETY: a plain query.
    if m.uid() != unsafe { libc::geteuid() } {
        return Err("it belongs to another user".into());
    }
    if m.mode() & 0o022 != 0 {
        return Err("others may write there".into());
    }
    Ok(())
}

/// What a compiled kernel depends on besides its text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Target {
    /// Compute capability (75), driver version as `cuDriverGetVersion` has it, link options.
    pub cc: i32,
    pub driver: i32,
    pub options: String,
}

impl Target {
    fn key(&self, ptx: &str) -> Vec<u8> {
        format!(
            "cc {}\ndriver {}\noptions {}\n{ptx}",
            self.cc, self.driver, self.options
        )
        .into()
    }
}

/// FNV-1a. The key itself is in the file and compared, so a collision costs a compile only.
fn hash(bytes: &[u8], start: u64) -> u64 {
    bytes.iter().fold(start ^ 0xcbf2_9ce4_8422_2325, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
    })
}

fn file(dir: &Path, key: &[u8]) -> PathBuf {
    dir.join(format!(
        "{:016x}{:016x}.{EXTENSION}",
        hash(key, 0),
        hash(key, 0x9e37)
    ))
}

fn pack(key: &[u8], cubin: &[u8]) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    for part in [key, cubin] {
        out.extend((part.len() as u64).to_le_bytes());
        out.extend(part);
    }
    out.extend(hash(&out, 0).to_le_bytes());
    out
}

/// The cubin of a file's bytes if they are whole and for `key`.
fn unpack(bytes: &[u8], key: &[u8]) -> Option<Vec<u8>> {
    let (body, sum) = bytes.split_at_checked(bytes.len().checked_sub(8)?)?;
    if hash(body, 0).to_le_bytes() != sum {
        return None;
    }
    let mut rest = body.strip_prefix(MAGIC)?;
    let mut part = || {
        let (n, r) = rest.split_at_checked(8)?;
        let n = usize::try_from(u64::from_le_bytes(n.try_into().ok()?)).ok()?;
        let (p, r) = r.split_at_checked(n)?;
        rest = r;
        Some(p)
    };
    let (k, cubin) = (part()?, part()?);
    (k == key && rest.is_empty() && !cubin.is_empty()).then(|| cubin.to_vec())
}

/// The compiled image of `ptx` for `target`: the store's, else `compile`'s, which is then
/// saved. `None` without a store: the caller loads the text itself.
pub(crate) fn image(
    ptx: &str,
    target: &Target,
    compile: impl FnOnce() -> Result<Vec<u8>, String>,
) -> Option<Result<Vec<u8>, String>> {
    let dir = DIR.lock().unwrap_or_else(|e| e.into_inner()).clone()?;
    Some(image_in(&dir, ptx, target, compile))
}

fn image_in(
    dir: &Path,
    ptx: &str,
    target: &Target,
    compile: impl FnOnce() -> Result<Vec<u8>, String>,
) -> Result<Vec<u8>, String> {
    let key = target.key(ptx);
    let at = file(dir, &key);
    if let Some(cubin) = fs::read(&at).ok().and_then(|b| unpack(&b, &key)) {
        // Used now: the clean-up goes by this time.
        let _ = fs::File::options()
            .append(true)
            .open(&at)
            .and_then(|f| f.set_modified(SystemTime::now()));
        HITS.fetch_add(1, Ordering::Relaxed);
        return Ok(cubin);
    }
    let cubin = compile()?;
    COMPILED.fetch_add(1, Ordering::Relaxed);
    if let Err(e) = save(dir, &at, &pack(&key, &cubin)) {
        static WARNED: std::sync::Once = std::sync::Once::new();
        WARNED.call_once(|| {
            tracing::warn!("compiled kernels are not saved in {}: {e}", dir.display());
        });
    }
    Ok(cubin)
}

/// The kernel at `at` turned out unusable (the driver refused it): compiled anew next time.
pub(crate) fn forget(ptx: &str, target: &Target) {
    if let Some(dir) = DIR.lock().unwrap_or_else(|e| e.into_inner()).clone() {
        let _ = fs::remove_file(file(&dir, &target.key(ptx)));
    }
}

fn save(dir: &Path, at: &Path, bytes: &[u8]) -> std::io::Result<()> {
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let part = dir.join(format!("{}.{n}.part", std::process::id()));
    let written = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&part)
        .and_then(|mut f| f.write_all(bytes))
        .and_then(|()| fs::rename(&part, at));
    if written.is_err() {
        let _ = fs::remove_file(&part);
    }
    written?;
    trim(dir, MOST_BYTES);
    Ok(())
}

/// Removes the files unused for longest until the rest is at most `most` bytes, and what a
/// server that died left half written (an hour old).
fn trim(dir: &Path, most: u64) {
    let Ok(list) = fs::read_dir(dir) else { return };
    let mut files = vec![];
    for e in list.flatten() {
        let (path, Ok(m)) = (e.path(), e.metadata()) else {
            continue;
        };
        let used = m.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        match path.extension().and_then(|x| x.to_str()) {
            Some(EXTENSION) => files.push((used, m.len(), path)),
            Some("part") if used.elapsed().is_ok_and(|a| a.as_secs() > 3600) => {
                let _ = fs::remove_file(path);
            }
            _ => {}
        }
    }
    files.sort();
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    for (_, size, path) in files {
        if total <= most {
            break;
        }
        if fs::remove_file(path).is_ok() {
            total -= size;
        }
    }
}
