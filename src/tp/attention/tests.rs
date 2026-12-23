use super::*;
use crate::tp::{Axis, Node, Param, Part, Ports, Relation, Site, Variant, candidates, choose};

fn layer(n: u64, k: u64) -> Program {
    let mut g = Program::default();
    let mut axis = |size, relation| {
        let id = g.axes.len() as Id;
        g.axes.push(Axis { id, size, relation });
    };
    if k == 1 {
        axis(k, Relation::Whole);
        axis(n, Relation::Free);
    } else {
        axis(k, Relation::Free);
        axis(n, Relation::Group(0, n / k));
    }
    g.attention.insert(1, (0, 128));
    let mut parts = vec![];
    for (param, size) in [(0, k), (1, n)] {
        g.params.push(Param {
            file: 0,
            tensor: param,
            name: param.to_string(),
            shape: vec![size, 16384],
            ty: crate::ggml::types::F32,
            bytes: size * 65536,
            offset: 0,
        });
        parts.push(Part {
            param,
            dim: 0,
            base: 0,
            axes: vec![param],
        });
    }
    g.nodes.push(Node {
        site: Site {
            space: 0,
            slot: 0,
            op: 0,
            occurrence: 0,
        },
        inputs: vec![],
        outputs: vec![0],
        parts,
        effects: vec![],
        variants: vec![Variant::full()],
        ports: Ports {
            outputs: vec![vec![]],
            sums: vec![vec![vec![1]]],
            ..Default::default()
        },
    });
    g
}

fn limits(ranks: usize) -> Vec<Limit> {
    vec![
        Limit {
            vram: u64::MAX,
            speed: 1000,
            sum_ns: sum_ns(ranks)
        };
        ranks
    ]
}

#[test]
fn all_local_lookups_match_the_global_heads() {
    for n in 1..=32 {
        for k in 1..=16 {
            let g = layer(n, k);
            if n % k != 0 {
                assert!(g.check().is_err());
                continue;
            }
            g.check().unwrap();
            for ranks in 2..=8 {
                let limits = limits(ranks);
                let (cuts, _) = candidates(&g, &limits).unwrap();
                let best = choose(&g, &limits, &cuts);
                if paged::supported(128, n as i64, k as i64) || !cuts.is_empty() {
                    assert!(best.is_ok(), "{n}/{k} over {ranks}");
                }
                for c in cuts.iter().chain(best.iter()) {
                    let held = Held::new(&g.axes, &c.maps).unwrap();
                    for r in 0..held.ranks {
                        let q = held.axis(1, r)[0];
                        let kv = held.axis(0, r)[0];
                        assert!(paged::supported(128, q.len as i64, kv.len as i64));
                        for j in 0..q.len {
                            assert_eq!(kv.at + j / (q.len / kv.len), (q.at + j) / (n / k));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn replicas_and_sums_have_a_price() {
    let g = layer(32, 2);
    let mut limits = limits(3);
    let (cuts, _) = candidates(&g, &limits).unwrap();
    let best = choose(&g, &limits, &cuts).unwrap();
    assert_eq!(best.cost.replica_ns, 2 * 128 * 4 * CACHE_TOKENS);
    assert_eq!(best.cost.sums_ns, 2 * FOLLOWER_NS);
    assert_eq!(best.cost.bytes, [13 * 65536, 10 * 65536, 13 * 65536]);
    limits[0].sum_ns = 1 << 30;
    assert!(choose(&g, &limits, &cuts).unwrap().maps.is_empty());
}
