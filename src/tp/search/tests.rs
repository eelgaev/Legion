use super::*;
use crate::tp::program::{Axis, Dim, Node, Param, Part, Site, Variant};
use crate::tp::proof::{Linear, Ports};

fn even(n: usize) -> Vec<Limit> {
    let one = Limit {
        vram: u64::MAX,
        speed: 1000,
        sum_ns: 0,
    };
    vec![one; n]
}

fn lens(p: &[Vec<Run>]) -> Vec<u64> {
    p.iter().map(|r| r.iter().map(|x| x.len).sum()).collect()
}

/// `layers` FFNs `x + down(up(norm(x)))` of `rows[i]` rows, F32 (`F16` where `half[i]`), whose
/// row counts are one number in the metadata if `tied`.
fn ffns(rows: &[u64], half: &[bool], tied: bool) -> Program {
    let mut g = Program::default();
    let axis = |g: &mut Program, size, relation| {
        let id = g.axes.len() as Id;
        g.axes.push(Axis { id, size, relation });
        id
    };
    let e = axis(&mut g, 64, Relation::Whole);
    let row = vec![vec![vec![e]]];
    let mut x = 0;
    let push = |g: &mut Program, inputs: &[Id], parts: Vec<Part>, ports: Ports| {
        let id = g.nodes.len() as Id;
        g.nodes.push(Node {
            site: Site {
                space: 0,
                slot: 0,
                op: 0,
                occurrence: id as u16,
            },
            inputs: inputs.to_vec(),
            outputs: vec![id],
            parts,
            effects: vec![],
            variants: vec![Variant::full()],
            ports,
        });
        id
    };
    let source = Ports {
        outputs: vec![row.clone()],
        ..Ports::default()
    };
    push(&mut g, &[], vec![], source);
    for (i, &n) in rows.iter().enumerate() {
        let k = axis(&mut g, n, Relation::Free);
        if tied {
            g.dims.push(Dim {
                file: 0,
                key: "rows".into(),
                element: None,
                axes: vec![k],
                unit: 1,
            });
        }
        let ty = if half[i] {
            crate::ggml::types::F16
        } else {
            crate::ggml::types::F32
        };
        let mut h = x;
        for (from, to) in [(e, k), (k, e)] {
            let param = g.params.len() as Id;
            g.params.push(Param {
                file: 0,
                tensor: param,
                name: format!("w{param}"),
                shape: vec![g.axes[from as usize].size, g.axes[to as usize].size],
                ty,
                offset: 0,
                bytes: 64 * n * if half[i] { 2 } else { 4 },
            });
            let part = |dim, a| Part {
                param,
                dim,
                base: 0,
                axes: vec![a],
            };
            let ports = Ports {
                inputs: vec![vec![vec![vec![from]]]],
                outputs: vec![vec![vec![vec![to]]]],
                sums: vec![vec![vec![from]]],
                linear: Linear::Each,
                ..Ports::default()
            };
            h = push(&mut g, &[h], vec![part(0, from), part(1, to)], ports);
        }
        let add = Ports {
            inputs: vec![row.clone(); 2],
            outputs: vec![row.clone()],
            linear: Linear::Joint,
            ..Ports::default()
        };
        x = push(&mut g, &[h, x], vec![], add);
    }
    g
}

/// Ten units over three ranks: four, three and three. Two over five leave three idle, and a
/// kernel that takes few counts gets those.
#[test]
fn odd() {
    let any = |_: usize, _: Run| true;
    let p = partitions(2560, 256, &even(3), any).unwrap();
    assert_eq!(lens(&p).iter().max(), Some(&1024));
    assert_eq!(lens(&p).iter().sum::<u64>(), 2560);
    let p = partitions(512, 256, &even(5), any).unwrap();
    assert_eq!(p.iter().filter(|r| r.is_empty()).count(), 3);
    let heads = |_: usize, r: Run| [1, 2, 4, 6, 8, 12, 16].contains(&r.len);
    let mut p = lens(&partitions(16, 1, &even(3), heads).unwrap());
    p.sort_unstable();
    assert_eq!(p, [4, 6, 6]);
    let mut p = lens(&partitions(16, 1, &even(5), heads).unwrap());
    p.sort_unstable();
    assert_eq!(p, [2, 2, 4, 4, 4]);
    assert!(partitions(16, 1, &even(2), |_, r| r.len == 7).is_err());
    // Twice as fast, twice as much.
    let mut two = even(2);
    two[0].speed = 2000;
    assert_eq!(lens(&partitions(768, 32, &two, any).unwrap()), [512, 256]);
}

/// Small cases against every way to do it.
#[test]
fn partitions_are_the_best() {
    for units in 1..=12u64 {
        for n in 2..=5usize {
            let mut ranks = even(n);
            ranks[0].speed = 1700;
            let legal = |r: usize, x: Run| !(x.len + r as u64).is_multiple_of(5);
            let time = |r: usize, len: u64| len as f64 * 1000.0 / ranks[r].speed as f64;
            let mut best = f64::INFINITY;
            for code in 0..(units + 1).pow(n as u32 - 1) {
                let (mut at, mut c, mut slow) = (0, code, 0f64);
                let mut ok = true;
                for r in 0..n {
                    let len = match r + 1 == n {
                        true => units.saturating_sub(at),
                        false => c % (units + 1),
                    };
                    c /= units + 1;
                    ok &= len == 0 || legal(r, Run { at, len });
                    slow = slow.max(time(r, len));
                    at += len;
                }
                if ok && at == units {
                    best = best.min(slow);
                }
            }
            let got = partitions(units, 1, &ranks, legal);
            let Ok(got) = got else {
                assert!(best.is_infinite(), "{units} over {n}: there is a way");
                continue;
            };
            let got = lens(&got);
            let slow = got
                .iter()
                .enumerate()
                .map(|(r, &l)| time(r, l))
                .fold(0.0, f64::max);
            assert!(
                (slow - best).abs() < 1e-9,
                "{units} over {n}: {slow} not {best}"
            );
        }
    }
}

/// One count for two layers of which only one is worth its sum: both are cut or none. On their
/// own, one.
#[test]
fn layer_bind() {
    let cuts = |tied, sum_ns| {
        let g = ffns(&[128, 128], &[false, true], tied);
        let mut two = even(2);
        two.iter_mut().for_each(|l| l.sum_ns = sum_ns);
        let (options, refused) = candidates(&g, &two).unwrap();
        assert_eq!(refused, Vec::<String>::new());
        choose(&g, &two, &options).unwrap().maps.len()
    };
    // The F32 layer's cut saves 32,768 ns and the F16 one's half of that.
    assert_eq!([cuts(false, 20_000), cuts(true, 20_000)], [1, 2]);
    assert_eq!([cuts(false, 30_000), cuts(true, 30_000)], [1, 0]);
}

/// Ranks that are slow in turn: every interval takes its slowest.
#[test]
fn skew() {
    let c = Cost {
        intervals: vec![vec![9, 1], vec![1, 9]],
        ..Cost::default()
    };
    assert_eq!(c.time(), 18);
}

/// A model that fits no rank whole is cut though that saves no time, and refused where even
/// that is too much.
#[test]
fn memory() {
    let g = ffns(&[128], &[false], true);
    let all: u64 = g.params.iter().map(|p| p.bytes).sum();
    let with = |vram| {
        let one = Limit {
            vram,
            speed: 1000,
            sum_ns: 1 << 30,
        };
        let (options, _) = candidates(&g, &[one; 2]).unwrap();
        choose(&g, &[one; 2], &options).map(|c| c.maps.len())
    };
    assert_eq!(with(all), Ok(0));
    assert_eq!(with(all / 2), Ok(1));
    assert!(with(all / 2 - 1).is_err());
}

/// 128 layers over five ranks, soon.
#[test]
fn many_layers() {
    let g = ffns(&[21504; 128], &[false; 128], true);
    let (options, _) = candidates(&g, &even(5)).unwrap();
    let best = choose(&g, &even(5), &options).unwrap();
    assert_eq!((best.maps.len(), best.joins.len()), (128, 128));
}

#[test]
fn shared_axis_obeys_both_quantization_blocks() {
    let mut g = ffns(&[512], &[false], false);
    g.params[1].ty = crate::ggml::types::Q8_0;
    let mut other = g.params[1].clone();
    other.ty = crate::ggml::types::Q4_K;
    g.params.push(other);
    let mut part = g.nodes[2].parts[0].clone();
    part.param = 2;
    g.nodes[2].parts.push(part);
    assert_eq!(edges(&g, &choices(&g)[0]), BTreeSet::from([0, 256, 512]));
}
