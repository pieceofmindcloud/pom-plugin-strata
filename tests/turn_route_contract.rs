use serde_json::Value;
use std::fs;
use std::path::PathBuf;

fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

#[test]
fn micro_turn_engine_route_is_declared_for_install_and_the_bridge() {
    let manifest: Value = serde_json::from_slice(
        &fs::read(root().join("release/manifest.json")).expect("release manifest"),
    )
    .expect("valid release manifest JSON");
    let routes = manifest["engine_routes"]["list"]
        .as_array()
        .expect("engine route declarations");
    let route = routes
        .iter()
        .find(|route| route["path"] == "turn")
        .expect("turn route");
    assert_eq!(route["accept"][0], "application/json");
    assert_eq!(route["produce"][0], "application/json");
    assert_eq!(route["timeout_s"], 10);
    assert_eq!(route["usage"]["unit"], "tokens");

    let runtime = fs::read_to_string(root().join("runtime/pom_strata_server.py"))
        .expect("runtime bridge source");
    assert!(runtime.contains("/pom/route/turn"));
    assert!(runtime.contains("def _pom_turn("));
    assert!(runtime.contains("def run_turn("));
    assert!(runtime.contains("top_logprobs\": 20"));
}
