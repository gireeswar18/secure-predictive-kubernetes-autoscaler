package autoscaler.policy

import rego.v1

valid_decisions := {"SCALE_UP", "SCALE_DOWN", "HOLD", "HOLD_COOLDOWN", "HOLD_GUARDRAIL"}

# ---------------------------------------------------------------------------
# 1. Input schema and field validation
# ---------------------------------------------------------------------------
deny contains "Missing required 'input' payload." if {
	not input
}

deny contains "Input payload must be a JSON object." if {
	input
	not is_object(input)
}

deny contains "Missing required 'recommendation' object." if {
	is_object(input)
	rec := object.get(input, "recommendation", null)
	not is_object(rec)
}

deny contains "Missing required 'resources' object." if {
	is_object(input)
	res := object.get(input, "resources", null)
	not is_object(res)
}

deny contains "Missing or empty 'recommendation.namespace'." if {
	is_object(input.recommendation)
	ns := object.get(input.recommendation, "namespace", "")
	not _non_empty_string(ns)
}

deny contains "Missing or empty 'recommendation.deployment_name'." if {
	is_object(input.recommendation)
	dep := object.get(input.recommendation, "deployment_name", "")
	not _non_empty_string(dep)
}

deny contains sprintf("Invalid or missing 'recommendation.decision': %v.", [object.get(input.recommendation, "decision", null)]) if {
	is_object(input.recommendation)
	dec := object.get(input.recommendation, "decision", null)
	not dec in valid_decisions
}

deny contains "Invalid 'recommendation.dry_run': must be a boolean." if {
	is_object(input.recommendation)
	dr := object.get(input.recommendation, "dry_run", null)
	not is_boolean(dr)
}

deny contains "Invalid or missing integer replica counts (current_replicas, raw_desired_replicas, recommended_replicas must be integers >= 1)." if {
	is_object(input.recommendation)
	some field_name in ["current_replicas", "raw_desired_replicas", "recommended_replicas"]
	val := object.get(input.recommendation, field_name, null)
	not _positive_int(val)
}

deny contains "Invalid or missing replica bounds (min_replicas >= 1 and max_replicas >= min_replicas required)." if {
	is_object(input.recommendation)
	min_r := object.get(input.recommendation, "min_replicas", null)
	max_r := object.get(input.recommendation, "max_replicas", null)
	not _valid_bounds(min_r, max_r)
}

deny contains "Invalid or out-of-range 'recommendation.predicted_cpu_util_percent': must be a number in [0, 100]." if {
	is_object(input.recommendation)
	pred := object.get(input.recommendation, "predicted_cpu_util_percent", null)
	not _pct_in_range(pred)
}

deny contains "Missing or non-numeric threshold/cooldown/epoch fields in 'recommendation'." if {
	is_object(input.recommendation)
	some field_name in [
		"target_cpu_util_percent",
		"scale_up_threshold_percent",
		"scale_down_threshold_percent",
		"cooldown_seconds",
		"now_epoch",
	]
	val := object.get(input.recommendation, field_name, null)
	not is_number(val)
}

deny contains "Missing or invalid positive numeric fields in 'resources'." if {
	is_object(input.resources)
	some field_name in [
		"per_replica_cpu_request_cores",
		"per_replica_mem_request_mib",
		"node_allocatable_cpu_cores",
		"node_allocatable_mem_mib",
		"max_cluster_cpu_utilization_fraction",
		"max_cluster_mem_utilization_fraction",
	]
	val := object.get(input.resources, field_name, null)
	not _positive_number(val)
}

deny contains "Resource utilization fractions must be in (0, 1]." if {
	is_object(input.resources)
	some field_name in ["max_cluster_cpu_utilization_fraction", "max_cluster_mem_utilization_fraction"]
	val := object.get(input.resources, field_name, null)
	is_number(val)
	val > 1
}

# ---------------------------------------------------------------------------
# 2. Target CPU (50%) and hysteresis threshold configuration checks
# ---------------------------------------------------------------------------
deny contains sprintf("Unsupported target_cpu_util_percent=%v: policy requires 50%%.", [rec.target_cpu_util_percent]) if {
	rec := input.recommendation
	is_number(rec.target_cpu_util_percent)
	rec.target_cpu_util_percent != 50
}

deny contains "Invalid hysteresis thresholds: scale_down_threshold_percent must be < target <= scale_up_threshold_percent." if {
	rec := input.recommendation
	is_number(rec.scale_down_threshold_percent)
	is_number(rec.scale_up_threshold_percent)
	is_number(rec.target_cpu_util_percent)
	not _valid_hysteresis(rec.scale_down_threshold_percent, rec.target_cpu_util_percent, rec.scale_up_threshold_percent)
}

# ---------------------------------------------------------------------------
# 3. Replica bounds & decision consistency checks
# ---------------------------------------------------------------------------
deny contains sprintf("recommended_replicas (%d) is below min_replicas (%d).", [rec.recommended_replicas, rec.min_replicas]) if {
	rec := input.recommendation
	_positive_int(rec.recommended_replicas)
	_positive_int(rec.min_replicas)
	rec.recommended_replicas < rec.min_replicas
}

deny contains sprintf("recommended_replicas (%d) exceeds max_replicas (%d).", [rec.recommended_replicas, rec.max_replicas]) if {
	rec := input.recommendation
	_positive_int(rec.recommended_replicas)
	_positive_int(rec.max_replicas)
	rec.recommended_replicas > rec.max_replicas
}

deny contains "Decision 'SCALE_UP' requires recommended_replicas > current_replicas." if {
	rec := input.recommendation
	rec.decision == "SCALE_UP"
	_positive_int(rec.recommended_replicas)
	_positive_int(rec.current_replicas)
	rec.recommended_replicas <= rec.current_replicas
}

deny contains "Decision 'SCALE_DOWN' requires recommended_replicas < current_replicas." if {
	rec := input.recommendation
	rec.decision == "SCALE_DOWN"
	_positive_int(rec.recommended_replicas)
	_positive_int(rec.current_replicas)
	rec.recommended_replicas >= rec.current_replicas
}

deny contains sprintf("Decision '%s' must keep recommended_replicas (%d) equal to current_replicas (%d).", [rec.decision, rec.recommended_replicas, rec.current_replicas]) if {
	rec := input.recommendation
	rec.decision in {"HOLD", "HOLD_COOLDOWN", "HOLD_GUARDRAIL"}
	_positive_int(rec.recommended_replicas)
	_positive_int(rec.current_replicas)
	rec.recommended_replicas != rec.current_replicas
}

# ---------------------------------------------------------------------------
# 4. Permitted scale-up / scale-down & proportional 50%-target checks
# ---------------------------------------------------------------------------
deny contains sprintf("Scale-up denied: predicted CPU %.2f%% is below scale_up_threshold %.2f%%.", [rec.predicted_cpu_util_percent, rec.scale_up_threshold_percent]) if {
	rec := input.recommendation
	_positive_int(rec.recommended_replicas)
	_positive_int(rec.current_replicas)
	rec.recommended_replicas > rec.current_replicas
	is_number(rec.predicted_cpu_util_percent)
	is_number(rec.scale_up_threshold_percent)
	rec.predicted_cpu_util_percent < rec.scale_up_threshold_percent
}

deny contains sprintf("Scale-up denied: recommended_replicas (%d) exceeds proportional 50%% target (%d).", [rec.recommended_replicas, prop]) if {
	rec := input.recommendation
	_positive_int(rec.recommended_replicas)
	_positive_int(rec.current_replicas)
	rec.recommended_replicas > rec.current_replicas
	_pct_in_range(rec.predicted_cpu_util_percent)
	_positive_number(rec.target_cpu_util_percent)
	prop := _scale_up_proportional_cap(rec)
	rec.recommended_replicas > prop
}

deny contains sprintf("Scale-down denied: predicted CPU %.2f%% exceeds scale_down_threshold %.2f%%.", [rec.predicted_cpu_util_percent, rec.scale_down_threshold_percent]) if {
	rec := input.recommendation
	_positive_int(rec.recommended_replicas)
	_positive_int(rec.current_replicas)
	rec.recommended_replicas < rec.current_replicas
	is_number(rec.predicted_cpu_util_percent)
	is_number(rec.scale_down_threshold_percent)
	rec.predicted_cpu_util_percent > rec.scale_down_threshold_percent
}

deny contains sprintf("Scale-down denied: recommended_replicas (%d) is below proportional 50%% target (%d).", [rec.recommended_replicas, prop]) if {
	rec := input.recommendation
	_positive_int(rec.recommended_replicas)
	_positive_int(rec.current_replicas)
	rec.recommended_replicas < rec.current_replicas
	_pct_in_range(rec.predicted_cpu_util_percent)
	_positive_number(rec.target_cpu_util_percent)
	prop := max([1, ceil((rec.current_replicas * rec.predicted_cpu_util_percent) / rec.target_cpu_util_percent)])
	rec.recommended_replicas < prop
}

deny contains sprintf("Scale-down denied: projected per-replica CPU (%.2f%%) would breach scale_up_threshold (%.2f%%).", [proj, rec.scale_up_threshold_percent]) if {
	rec := input.recommendation
	_positive_int(rec.recommended_replicas)
	_positive_int(rec.current_replicas)
	rec.recommended_replicas < rec.current_replicas
	_pct_in_range(rec.predicted_cpu_util_percent)
	is_number(rec.scale_up_threshold_percent)
	proj := (rec.current_replicas * rec.predicted_cpu_util_percent) / rec.recommended_replicas
	proj >= rec.scale_up_threshold_percent
}

# ---------------------------------------------------------------------------
# 5. Cooldown restriction check
# ---------------------------------------------------------------------------
deny contains "Invalid cooldown timestamps: now_epoch < last_scale_epoch." if {
	rec := input.recommendation
	last := object.get(rec, "last_scale_epoch", null)
	last != null
	is_number(last)
	is_number(rec.now_epoch)
	rec.now_epoch < last
}

deny contains sprintf("Cooldown restriction violated: %v seconds elapsed < required %v seconds.", [elapsed, rec.cooldown_seconds]) if {
	rec := input.recommendation
	_positive_int(rec.recommended_replicas)
	_positive_int(rec.current_replicas)
	rec.recommended_replicas != rec.current_replicas
	last := object.get(rec, "last_scale_epoch", null)
	last != null
	is_number(last)
	is_number(rec.now_epoch)
	is_number(rec.cooldown_seconds)
	rec.now_epoch >= last
	elapsed := rec.now_epoch - last
	elapsed < rec.cooldown_seconds
}

# ---------------------------------------------------------------------------
# 6. Cluster CPU and memory resource limit checks
# ---------------------------------------------------------------------------
deny contains sprintf("CPU resource limit exceeded: %.2f cores requested > %.2f cores budget.", [req_cpu, max_cpu]) if {
	rec := input.recommendation
	res := input.resources
	_positive_int(rec.recommended_replicas)
	_positive_number(res.per_replica_cpu_request_cores)
	_positive_number(res.node_allocatable_cpu_cores)
	_positive_number(res.max_cluster_cpu_utilization_fraction)
	req_cpu := rec.recommended_replicas * res.per_replica_cpu_request_cores
	max_cpu := res.node_allocatable_cpu_cores * res.max_cluster_cpu_utilization_fraction
	req_cpu > max_cpu
}

deny contains sprintf("Memory resource limit exceeded: %.2f MiB requested > %.2f MiB budget.", [req_mem, max_mem]) if {
	rec := input.recommendation
	res := input.resources
	_positive_int(rec.recommended_replicas)
	_positive_number(res.per_replica_mem_request_mib)
	_positive_number(res.node_allocatable_mem_mib)
	_positive_number(res.max_cluster_mem_utilization_fraction)
	req_mem := rec.recommended_replicas * res.per_replica_mem_request_mib
	max_mem := res.node_allocatable_mem_mib * res.max_cluster_mem_utilization_fraction
	req_mem > max_mem
}

# ---------------------------------------------------------------------------
# 7. Optional dynamic standby pool & replenishment validation (when input.standby is provided)
# ---------------------------------------------------------------------------
deny contains "Invalid 'standby' object: must be a JSON object when provided." if {
	st := object.get(input, "standby", null)
	st != null
	not is_object(st)
}

deny contains sprintf("Invalid standby.required_standby_count (%v): must be integer in [0, max_standby_replicas].", [st.required_standby_count]) if {
	st := object.get(input, "standby", null)
	is_object(st)
	req := object.get(st, "required_standby_count", null)
	max_s := object.get(st, "max_standby_replicas", 4)
	not is_number(req)
}

deny contains sprintf("Standby required_standby_count (%d) exceeds max_standby_replicas (%d).", [st.required_standby_count, st.max_standby_replicas]) if {
	st := object.get(input, "standby", null)
	is_object(st)
	is_number(st.required_standby_count)
	is_number(st.max_standby_replicas)
	st.required_standby_count > st.max_standby_replicas
}

deny contains sprintf("Negative standby.required_standby_count (%v) is not permitted.", [st.required_standby_count]) if {
	st := object.get(input, "standby", null)
	is_object(st)
	is_number(st.required_standby_count)
	st.required_standby_count < 0
}

deny contains sprintf("Combined active + standby CPU requests (%.2f cores) exceed cluster budget (%.2f cores).", [total_cpu, max_cpu]) if {
	st := object.get(input, "standby", null)
	is_object(st)
	is_number(st.required_standby_count)
	st.required_standby_count > 0
	rec := input.recommendation
	res := input.resources
	_positive_int(rec.recommended_replicas)
	_positive_number(res.per_replica_cpu_request_cores)
	_positive_number(res.node_allocatable_cpu_cores)
	_positive_number(res.max_cluster_cpu_utilization_fraction)
	total_cpu := (rec.recommended_replicas + st.required_standby_count) * res.per_replica_cpu_request_cores
	max_cpu := res.node_allocatable_cpu_cores * res.max_cluster_cpu_utilization_fraction
	total_cpu > max_cpu
}

# ---------------------------------------------------------------------------
# Helpers & Structured Result
# ---------------------------------------------------------------------------
_non_empty_string(x) if {
	is_string(x)
	count(trim_space(x)) > 0
}

_positive_int(x) if {
	is_number(x)
	floor(x) == x
	x >= 1
}

_positive_number(x) if {
	is_number(x)
	x > 0
}

_pct_in_range(x) if {
	is_number(x)
	x >= 0
	x <= 100
}

_valid_bounds(min_r, max_r) if {
	_positive_int(min_r)
	_positive_int(max_r)
	max_r >= min_r
}

_scale_up_proportional_cap(rec) := max([
	ceil((rec.current_replicas * rec.predicted_cpu_util_percent) / rec.target_cpu_util_percent),
	rec.current_replicas + 1,
]) if {
	rec.predicted_cpu_util_percent == rec.scale_up_threshold_percent
} else := ceil((rec.current_replicas * rec.predicted_cpu_util_percent) / rec.target_cpu_util_percent)

_valid_hysteresis(down_t, target_t, up_t) if {
	down_t >= 0
	down_t < target_t
	target_t <= up_t
	up_t <= 100
}

allow if {
	count(deny) == 0
}

default allow := false

decision := "ALLOW" if {
	allow
} else := "DENY"

reasons := ["All OPA autoscaling policy checks passed."] if {
	allow
} else := sort([msg | some msg in deny])

result := {
	"allow": allow,
	"decision": decision,
	"reasons": reasons,
	"violations": sort([msg | some msg in deny]),
	"target_cpu_util_percent": object.get(object.get(input, "recommendation", {}), "target_cpu_util_percent", null),
}
