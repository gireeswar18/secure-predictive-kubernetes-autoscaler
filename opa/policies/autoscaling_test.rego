package autoscaler.policy_test

import rego.v1

import data.autoscaler.policy

_base_input := {
	"recommendation": {
		"namespace": "lstm-experiments",
		"deployment_name": "workload-primary",
		"decision": "HOLD",
		"current_replicas": 1,
		"raw_desired_replicas": 1,
		"recommended_replicas": 1,
		"predicted_cpu_util_percent": 32.3517,
		"target_cpu_util_percent": 50.0,
		"scale_up_threshold_percent": 50.0,
		"scale_down_threshold_percent": 35.0,
		"min_replicas": 1,
		"max_replicas": 5,
		"cooldown_seconds": 900,
		"now_epoch": 1796912100,
		"last_scale_epoch": null,
		"dry_run": true,
	},
	"resources": {
		"per_replica_cpu_request_cores": 0.8,
		"per_replica_mem_request_mib": 256.0,
		"node_allocatable_cpu_cores": 12.0,
		"node_allocatable_mem_mib": 6816.76,
		"max_cluster_cpu_utilization_fraction": 0.8,
		"max_cluster_mem_utilization_fraction": 0.8,
	},
}

test_allow_hold_stage1_telemetry if {
	res := policy.result with input as _base_input
	res.allow == true
	res.decision == "ALLOW"
	count(res.violations) == 0
}

test_allow_scale_up_50pct_target if {
	inp := json.patch(_base_input, [
		{"op": "replace", "path": "/recommendation/decision", "value": "SCALE_UP"},
		{"op": "replace", "path": "/recommendation/predicted_cpu_util_percent", "value": 72.0},
		{"op": "replace", "path": "/recommendation/raw_desired_replicas", "value": 2},
		{"op": "replace", "path": "/recommendation/recommended_replicas", "value": 2},
	])
	res := policy.result with input as inp
	res.allow == true
	res.decision == "ALLOW"
}

test_allow_scale_up_exact_50pct_boundary if {
	inp := json.patch(_base_input, [
		{"op": "replace", "path": "/recommendation/decision", "value": "SCALE_UP"},
		{"op": "replace", "path": "/recommendation/predicted_cpu_util_percent", "value": 50.0},
		{"op": "replace", "path": "/recommendation/raw_desired_replicas", "value": 2},
		{"op": "replace", "path": "/recommendation/recommended_replicas", "value": 2},
	])
	res := policy.result with input as inp
	res.allow == true
	res.decision == "ALLOW"
}

test_deny_scale_up_below_50pct_boundary if {
	inp := json.patch(_base_input, [
		{"op": "replace", "path": "/recommendation/decision", "value": "SCALE_UP"},
		{"op": "replace", "path": "/recommendation/predicted_cpu_util_percent", "value": 49.9},
		{"op": "replace", "path": "/recommendation/raw_desired_replicas", "value": 2},
		{"op": "replace", "path": "/recommendation/recommended_replicas", "value": 2},
	])
	res := policy.result with input as inp
	res.allow == false
	res.decision == "DENY"
}

test_allow_scale_down_with_safeguards if {
	inp := json.patch(_base_input, [
		{"op": "replace", "path": "/recommendation/decision", "value": "SCALE_DOWN"},
		{"op": "replace", "path": "/recommendation/current_replicas", "value": 2},
		{"op": "replace", "path": "/recommendation/predicted_cpu_util_percent", "value": 22.0},
		{"op": "replace", "path": "/recommendation/raw_desired_replicas", "value": 1},
		{"op": "replace", "path": "/recommendation/recommended_replicas", "value": 1},
	])
	res := policy.result with input as inp
	res.allow == true
}

test_deny_max_replicas_exceeded if {
	inp := json.patch(_base_input, [
		{"op": "replace", "path": "/recommendation/decision", "value": "SCALE_UP"},
		{"op": "replace", "path": "/recommendation/current_replicas", "value": 5},
		{"op": "replace", "path": "/recommendation/predicted_cpu_util_percent", "value": 80.0},
		{"op": "replace", "path": "/recommendation/raw_desired_replicas", "value": 8},
		{"op": "replace", "path": "/recommendation/recommended_replicas", "value": 6},
	])
	res := policy.result with input as inp
	res.allow == false
	res.decision == "DENY"
}

test_deny_wrong_cpu_target if {
	inp := json.patch(_base_input, [
		{"op": "replace", "path": "/recommendation/target_cpu_util_percent", "value": 60.0},
	])
	res := policy.result with input as inp
	res.allow == false
	res.decision == "DENY"
}

test_deny_cooldown_active if {
	inp := json.patch(_base_input, [
		{"op": "replace", "path": "/recommendation/decision", "value": "SCALE_UP"},
		{"op": "replace", "path": "/recommendation/predicted_cpu_util_percent", "value": 72.0},
		{"op": "replace", "path": "/recommendation/raw_desired_replicas", "value": 2},
		{"op": "replace", "path": "/recommendation/recommended_replicas", "value": 2},
		{"op": "replace", "path": "/recommendation/last_scale_epoch", "value": 1796911800},
	])
	res := policy.result with input as inp
	res.allow == false
	res.decision == "DENY"
}

test_deny_cpu_resource_limit_exceeded if {
	inp := json.patch(_base_input, [
		{"op": "replace", "path": "/recommendation/decision", "value": "SCALE_UP"},
		{"op": "replace", "path": "/recommendation/current_replicas", "value": 2},
		{"op": "replace", "path": "/recommendation/predicted_cpu_util_percent", "value": 75.0},
		{"op": "replace", "path": "/recommendation/raw_desired_replicas", "value": 3},
		{"op": "replace", "path": "/recommendation/recommended_replicas", "value": 3},
		{"op": "replace", "path": "/resources/node_allocatable_cpu_cores", "value": 2.0},
	])
	res := policy.result with input as inp
	res.allow == false
	res.decision == "DENY"
}

test_deny_missing_fields if {
	res := policy.result with input as {"recommendation": {"namespace": ""}}
	res.allow == false
	res.decision == "DENY"
	count(res.violations) >= 4
}

test_deny_empty_input if {
	res := policy.result with input as {}
	res.allow == false
	res.decision == "DENY"
	count(res.violations) >= 2
}
