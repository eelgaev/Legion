use super::*;

#[test]
fn layer_ranges() {
    assert_eq!(parse_range("8-31"), Ok((8, 31)));
    assert_eq!(parse_range("5"), Ok((5, 5)));
    assert!(parse_range("9-8").is_err());
    assert!(parse_range("a-b").is_err());
}

#[test]
fn options_from_flags() {
    let args = ControlVectorArgs {
        control_vector: Some("/v/x.gguf:0.5".into()),
        control_vector_layers: Some((1, 2)),
        control_vector_mode: Some(ModeArg::Project),
    };
    let o = args.options(true).unwrap();
    assert_eq!((o.path.to_str(), o.scale), (Some("/v/x.gguf"), 0.5));
    assert_eq!(
        (o.layers, o.mode, o.default_on),
        (Some((1, 2)), Some(Mode::Project), true)
    );
    assert!(ControlVectorArgs::default().options(true).is_none());
}

#[test]
fn a_served_vector_is_off_unless_told_otherwise() {
    #[derive(clap::Parser)]
    struct Cli {
        #[command(flatten)]
        v: ControlVectorServe,
    }
    let parse = |args: &[&str]| {
        let argv = std::iter::once(&"x").chain(args);
        <Cli as clap::Parser>::try_parse_from(argv).map(|c| c.v.options())
    };
    assert!(parse(&[]).unwrap().is_none());
    let file = ["--control-vector", "a.gguf:0.5"];
    assert!(!parse(&file).unwrap().unwrap().default_on);
    let with = |more: &[&str]| parse(&[&file[..], more].concat()).unwrap().unwrap();
    assert!(with(&["--control-vector-default", "on"]).default_on);
    assert!(!with(&["--control-vector-default", "off"]).default_on);
    let o = with(&[
        "--control-vector-layers",
        "8-31",
        "--control-vector-mode",
        "project",
    ]);
    assert_eq!((o.layers, o.mode), (Some((8, 31)), Some(Mode::Project)));
    assert!(parse(&["--control-vector-layers", "8-31"]).is_err());
    assert!(!o.override_weights);
    // In the weights: always on, so no default to choose.
    let o = with(&["--control-vector-override"]);
    assert!(o.override_weights && o.default_on);
    assert_eq!(o.scale, 0.5);
    assert!(parse(&["--control-vector-override"]).is_err());
    let both = [
        "--control-vector-override",
        "--control-vector-default",
        "off",
    ];
    assert!(parse(&[&file[..], &both].concat()).is_err());
}
