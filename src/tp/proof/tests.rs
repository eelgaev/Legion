use super::*;
use crate::tp::program::{Node, Site, Variant};

/// Builds small programs: axes, and nodes that make one value each.
#[derive(Default)]
struct Toy(Program);

impl Toy {
    fn axis(&mut self, size: u64, relation: Relation) -> Id {
        let id = self.0.axes.len() as Id;
        self.0.axes.push(Axis { id, size, relation });
        id
    }

    /// A node reading `inputs` as `ports` says, making a value of `out`.
    fn node(&mut self, inputs: &[Id], out: Dims, ports: Ports) -> Id {
        let id = self.0.nodes.len() as Id;
        let own = |v: &Id| self.0.nodes[*v as usize].ports.outputs[0].clone();
        let given = !ports.inputs.is_empty();
        let ports = Ports {
            inputs: if given {
                ports.inputs
            } else {
                inputs.iter().map(own).collect()
            },
            outputs: vec![out],
            ..ports
        };
        self.0.nodes.push(Node {
            site: Site {
                space: 0,
                slot: 0,
                op: 0,
                occurrence: id as u16,
            },
            inputs: inputs.to_vec(),
            outputs: vec![id],
            parts: vec![],
            effects: vec![],
            variants: vec![Variant::full()],
            ports,
        });
        id
    }

    /// `x[k]` projected over `k` into dims `out`.
    fn project(&mut self, x: Id, k: Vec<Vec<Id>>, out: Dims) -> Id {
        let ports = Ports {
            inputs: vec![vec![k.clone()]],
            sums: vec![k],
            linear: Linear::Each,
            ..Ports::default()
        };
        self.node(&[x], out, ports)
    }

    fn norm(&mut self, x: Id) -> Id {
        let out = self.0.nodes[x as usize].ports.outputs[0].clone();
        let full = true;
        self.node(
            &[x],
            out,
            Ports {
                full,
                ..Ports::default()
            },
        )
    }

    fn linear(&mut self, inputs: &[Id], linear: Linear) -> Id {
        let out = self.0.nodes[inputs[0] as usize].ports.outputs[0].clone();
        self.node(
            inputs,
            out,
            Ports {
                linear,
                ..Ports::default()
            },
        )
    }
}

fn run(at: u64, len: u64) -> Run {
    Run { at, len }
}

/// `n` times: `y = down(up(x))`, then `norm(y) + 2 y` (which the study's planner summed twice).
fn forks(n: usize) -> (Toy, Vec<Id>, Vec<Id>) {
    let mut t = Toy::default();
    let e = t.axis(2, Relation::Whole);
    let mut x = t.node(&[], vec![vec![vec![e]]], Ports::default());
    let (mut cut, mut ys) = (vec![], vec![]);
    for _ in 0..n {
        let k = t.axis(10, Relation::Free);
        let h = t.project(x, vec![vec![e]], vec![vec![vec![k]]]);
        let y = t.project(h, vec![vec![k]], vec![vec![vec![e]]]);
        let a = t.norm(y);
        let b = t.linear(&[y], Linear::Joint);
        x = t.linear(&[a, b], Linear::Joint);
        (cut.push(k), ys.push(y));
    }
    (t, cut, ys)
}

/// A partial result with two readers of which one needs the value: one sum, for both. With
/// unit weights and `x = [1, -2]` normed, that gives what the whole graph does.
#[test]
fn fork() {
    let (t, k, y) = forks(1);
    let maps = Maps::from([(k[0], vec![vec![run(0, 5)], vec![run(5, 5)]])]);
    let joins = derive(&t.0, &maps).unwrap();
    let [j] = &joins[..] else {
        panic!("{joins:?}");
    };
    assert_eq!((j.value, j.uses.len()), (y[0], 2));
    assert_eq!(derive(&t.0, &Maps::new()).unwrap(), []);

    // Each rank's part of `y`, summed where the join is, against ten channels at once.
    let norm = |v: [f64; 2]| {
        let s = ((v[0] * v[0] + v[1] * v[1]) / 2.0 + 1e-6).sqrt();
        v.map(|x| x / s)
    };
    let up = |v: [f64; 2]| v[0] + v[1];
    let tail = |y: [f64; 2]| [0, 1].map(|i| norm(y)[i] + 2.0 * y[i]);
    let x = norm([1.0, -2.0]);
    let part = 5.0 * up(x);
    let (whole, summed) = (tail([10.0 * up(x); 2]), tail([part + part; 2]));
    assert!((whole[0] - summed[0]).abs() < 1e-12);
    // Summing `2 y` again is the mistake: far off.
    assert!((norm([part * 2.0; 2])[0] + 2.0 * (4.0 * part) - whole[0]).abs() > 1.0);
}

/// A thousand of them on five ranks: a sum each, soon.
#[test]
fn a_thousand_forks() {
    let (t, cut, _) = forks(1000);
    let even: Vec<Vec<Run>> = (0..5).map(|r| vec![run(2 * r, 2)]).collect();
    let maps: Maps = cut.into_iter().map(|k| (k, even.clone())).collect();
    let joins = derive(&t.0, &maps).unwrap();
    assert_eq!(joins.len(), 1000);
}

/// A projection over cut entries joined to entries every rank has would count the latter once a
/// rank. With one owner for them it is right.
#[test]
fn suffix() {
    let mut t = Toy::default();
    let e = t.axis(2, Relation::Whole);
    let k = t.axis(4, Relation::Free);
    let rest = t.axis(2, Relation::Free);
    let x = t.node(&[], vec![vec![vec![e]]], Ports::default());
    let h = t.project(x, vec![vec![e]], vec![vec![vec![k]]]);
    let both = vec![vec![k], vec![rest]];
    let ports = Ports {
        inputs: vec![vec![vec![vec![k]]], vec![vec![vec![rest]]]],
        linear: Linear::Joint,
        ..Ports::default()
    };
    let joined = t.node(&[h, x], vec![both.clone()], ports);
    let y = t.project(joined, both, vec![vec![vec![e]]]);
    t.norm(y);
    let cut = (k, vec![vec![run(0, 2)], vec![run(2, 2)]]);
    let e = derive(&t.0, &Maps::from([cut.clone()])).unwrap_err();
    assert!(e.contains("more than one rank"), "{e}");
    let owner = (rest, vec![vec![run(0, 2)], vec![]]);
    let joins = derive(&t.0, &Maps::from([cut, owner])).unwrap();
    assert_eq!(joins.iter().map(|j| j.value).collect::<Vec<_>>(), [y]);
}

/// A reader that takes the same entries in another order is refused, though the sets agree.
#[test]
fn order() {
    let mut t = Toy::default();
    let e = t.axis(2, Relation::Whole);
    let keys = t.axis(4, Relation::Free);
    let values = t.axis(8, Relation::Mod(keys, 4));
    let given = t.axis(8, Relation::Free);
    let x = t.node(&[], vec![vec![vec![e]]], Ports::default());
    let h = t.project(x, vec![vec![e]], vec![vec![vec![values]]]);
    let y = t.project(h, vec![vec![given]], vec![vec![vec![e]]]);
    t.norm(y);
    let keys = (keys, vec![vec![run(0, 2)], vec![run(2, 2)]]);
    let with = |runs| derive(&t.0, &Maps::from([keys.clone(), (given, runs)]));
    // Each rank's value heads are its key heads' in both tiles.
    let right = vec![vec![run(0, 2), run(4, 2)], vec![run(2, 2), run(6, 2)]];
    assert_eq!(with(right).unwrap().len(), 1);
    let swapped = vec![vec![run(4, 2), run(0, 2)], vec![run(2, 2), run(6, 2)]];
    let e = with(swapped).unwrap_err();
    assert!(e.contains("order"), "{e}");
}

/// Sixteen query heads over four key/value heads, six, five and five to a rank: a rank holds
/// every key/value head its queries read, so two are on two ranks.
#[test]
fn shared_heads() {
    let mut t = Toy::default();
    let kv = t.axis(4, Relation::Free);
    let q = t.axis(16, Relation::Group(kv, 4));
    let width = t.axis(3, Relation::Whole);
    let maps = Maps::from([(q, vec![vec![run(0, 6)], vec![run(6, 5)], vec![run(11, 5)]])]);
    let h = Held::new(&t.0.axes, &maps).unwrap();
    let kept: Vec<_> = (0..3).map(|r| h.axis(kv, r)).collect();
    assert_eq!(kept, [[run(0, 2)], [run(1, 2)], [run(2, 2)]]);
    // Their rows in the projection.
    assert_eq!(h.dim(&[vec![width, q]], 1), [run(18, 15)]);
    // Cut at whole key/value heads instead, the queries follow.
    let maps = Maps::from([(kv, vec![vec![run(0, 2)], vec![run(2, 1)], vec![run(3, 1)]])]);
    let h = Held::new(&t.0.axes, &maps).unwrap();
    assert_eq!(h.axis(q, 1), [run(8, 4)]);
    // An axis that must stay whole.
    let maps = Maps::from([(width, vec![vec![run(0, 1)], vec![run(1, 2)]])]);
    assert!(Held::new(&t.0.axes, &maps).is_err());
}
