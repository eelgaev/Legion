use super::*;
use std::sync::mpsc::channel;

fn waits(a: &Arrivals) -> bool {
    let (sent, taken) = a.watch();
    sent.load(Ordering::Acquire) > taken
}

#[test]
fn a_request_waits_until_it_is_taken() {
    let arrivals = Arc::new(Arrivals::default());
    let (tx, rx) = channel();
    let rx = Counted {
        rx,
        arrivals: arrivals.clone(),
    };
    assert!(!waits(&arrivals));
    for i in 0..3 {
        tx.send(i).unwrap();
        arrivals.sent();
    }
    assert!(waits(&arrivals));
    assert_eq!(rx.recv(), Ok(0));
    assert_eq!(rx.try_recv(), Ok(1));
    assert!(waits(&arrivals));
    assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(2));
    assert!(!waits(&arrivals));
    // Nothing taken, nothing counted.
    assert!(rx.try_recv().is_err());
    assert!(rx.recv_timeout(Duration::ZERO).is_err());
    assert!(!waits(&arrivals));
}

/// The worker may take a request before its sender counted it: that request is no arrival, then or
/// once counted, and the next one still is.
#[test]
fn a_late_count_is_no_arrival_and_hides_none() {
    let arrivals = Arc::new(Arrivals::default());
    let (tx, rx) = channel();
    let rx = Counted {
        rx,
        arrivals: arrivals.clone(),
    };
    tx.send(0).unwrap();
    assert_eq!(rx.try_recv(), Ok(0));
    let (sent, taken) = arrivals.watch();
    assert!(sent.load(Ordering::Acquire) <= taken);
    arrivals.sent();
    assert!(sent.load(Ordering::Acquire) <= taken);
    tx.send(1).unwrap();
    arrivals.sent();
    assert!(sent.load(Ordering::Acquire) > taken);
}
