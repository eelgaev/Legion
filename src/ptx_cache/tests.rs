use super::*;
use std::os::unix::fs::PermissionsExt;

const PTX: &str = ".version 6.4\n.target sm_70\n";

fn target(driver: i32) -> Target {
    Target {
        cc: 75,
        driver,
        options: "none".into(),
    }
}

fn dir() -> tempfile::TempDir {
    let d = tempfile::tempdir().unwrap();
    fs::set_permissions(d.path(), fs::Permissions::from_mode(0o700)).unwrap();
    d
}

/// The image and whether it was compiled.
fn get(dir: &Path, ptx: &str, t: &Target, made: &[u8]) -> (Vec<u8>, bool) {
    let mut compiled = false;
    let image = image_in(dir, ptx, t, || {
        compiled = true;
        Ok(made.to_vec())
    });
    (image.unwrap(), compiled)
}

fn only_file(dir: &Path) -> PathBuf {
    let all: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    assert_eq!(all.len(), 1, "{all:?}");
    all[0].clone()
}

#[test]
fn a_miss_compiles_and_a_hit_does_not() {
    let d = dir();
    assert_eq!(
        get(d.path(), PTX, &target(1), b"one"),
        (b"one".to_vec(), true)
    );
    assert_eq!(
        get(d.path(), PTX, &target(1), b"two"),
        (b"one".to_vec(), false)
    );
    let mode = fs::metadata(only_file(d.path()))
        .unwrap()
        .permissions()
        .mode();
    assert_eq!(mode & 0o777, 0o600);
}

#[test]
fn another_text_driver_gpu_or_option_misses() {
    let d = dir();
    get(d.path(), PTX, &target(1), b"one");
    assert!(get(d.path(), "other", &target(1), b"x").1);
    assert!(get(d.path(), PTX, &target(2), b"x").1);
    assert!(
        get(
            d.path(),
            PTX,
            &Target {
                cc: 70,
                ..target(1)
            },
            b"x"
        )
        .1
    );
    assert!(
        get(
            d.path(),
            PTX,
            &Target {
                options: "O1".into(),
                ..target(1)
            },
            b"x"
        )
        .1
    );
    assert_eq!(
        get(d.path(), PTX, &target(1), b"x"),
        (b"one".to_vec(), false)
    );
}

#[test]
fn a_damaged_or_foreign_file_is_replaced() {
    let d = dir();
    get(d.path(), PTX, &target(1), b"a kernel");
    let at = only_file(d.path());
    let good = fs::read(&at).unwrap();
    let mut flipped = good.clone();
    flipped[good.len() / 2] ^= 1;
    let foreign = pack(&target(1).key("another kernel"), b"not this one");
    for bad in [
        &good[..good.len() - 3],
        &flipped[..],
        b"",
        b"LGNPTX01",
        &foreign[..],
    ] {
        fs::write(&at, bad).unwrap();
        assert_eq!(
            get(d.path(), PTX, &target(1), b"again"),
            (b"again".to_vec(), true)
        );
        assert_eq!(
            get(d.path(), PTX, &target(1), b"x"),
            (b"again".to_vec(), false)
        );
    }
}

#[test]
fn a_directory_it_cannot_write_still_serves() {
    let d = dir();
    get(d.path(), PTX, &target(1), b"one");
    // Root writes anywhere: a file in the directory's place fails for everybody.
    let blocked = d.path().join("file");
    fs::write(&blocked, b"").unwrap();
    assert_eq!(
        get(&blocked, PTX, &target(1), b"two"),
        (b"two".to_vec(), true)
    );
    fs::set_permissions(d.path(), fs::Permissions::from_mode(0o500)).unwrap();
    assert_eq!(
        get(d.path(), PTX, &target(1), b"two"),
        (b"one".to_vec(), false)
    );
    assert_eq!(
        get(d.path(), "new", &target(1), b"new"),
        (b"new".to_vec(), true)
    );
    fs::set_permissions(d.path(), fs::Permissions::from_mode(0o700)).unwrap();
}

#[test]
fn a_directory_others_may_write_is_refused() {
    let d = dir();
    assert!(ready(d.path()).is_ok());
    fs::set_permissions(d.path(), fs::Permissions::from_mode(0o777)).unwrap();
    assert!(ready(d.path()).is_err());
    let made = d.path().join("a/b");
    fs::set_permissions(d.path(), fs::Permissions::from_mode(0o700)).unwrap();
    ready(&made).unwrap();
    assert_eq!(
        fs::metadata(&made).unwrap().permissions().mode() & 0o777,
        0o700
    );
}

#[test]
fn the_files_unused_for_longest_go_first() {
    let d = dir();
    for (i, name) in ["old", "used", "new"].iter().enumerate() {
        let at = d.path().join(format!("{name}.cubin"));
        fs::write(&at, [0; 100]).unwrap();
        let when = SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1000 + i as u64);
        fs::File::options()
            .append(true)
            .open(&at)
            .unwrap()
            .set_modified(when)
            .unwrap();
    }
    trim(d.path(), 200);
    assert!(!d.path().join("old.cubin").exists());
    assert!(d.path().join("used.cubin").exists() && d.path().join("new.cubin").exists());
}

#[test]
fn servers_starting_together_all_get_the_kernel() {
    let d = dir();
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                for i in 0..20 {
                    let ptx = format!("kernel {i}");
                    let made = format!("image {i}");
                    let got = get(d.path(), &ptx, &target(1), made.as_bytes()).0;
                    assert_eq!(got, made.as_bytes());
                }
            });
        }
    });
    assert_eq!(fs::read_dir(d.path()).unwrap().count(), 20);
}

#[test]
fn the_default_place() {
    let p = |s: &str| Some(PathBuf::from(s));
    let at = |a, b, c, root, home| default_from(a, b, c, root, home);
    let service = at(p("/var/cache/legion:/x"), p("/c"), p("/h"), true, None);
    assert_eq!(service, p("/var/cache/legion/kernels"));
    assert_eq!(
        at(None, p("/c"), p("/h"), false, None),
        p("/c/legion/kernels")
    );
    assert_eq!(
        at(None, None, p("/h"), false, None),
        p("/h/.cache/legion/kernels")
    );
    // A service without HOME.
    assert_eq!(
        at(None, None, None, true, None),
        p("/var/cache/legion/kernels")
    );
    assert_eq!(
        at(None, None, None, false, p("/home/a")),
        p("/home/a/.cache/legion/kernels")
    );
    assert_eq!(at(None, None, None, false, None), None);
    assert_eq!(at(None, None, p("relative"), false, None), None);
}
