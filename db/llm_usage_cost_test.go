package db

import (
	"fmt"
	"math"
	"testing"
	"time"
)

// costProfiles saves a priced profile (EUR per million tokens: input 2.00,
// output 4.00, cache read 0.20, cache write 2.50) and an unpriced one.
func costProfiles(t *testing.T, d *DB) (priced, unpriced string) {
	t.Helper()
	suffix := time.Now().UnixNano()
	priced, unpriced = fmt.Sprintf("t-cost-priced-%d", suffix), fmt.Sprintf("t-cost-unpriced-%d", suffix)
	for _, p := range []*LLMProfile{
		{Name: priced, Format: "anthropic", Model: "m", APIKey: "k",
			PriceInputPerM: 2, PriceOutputPerM: 4, PriceCacheReadPerM: 0.2, PriceCacheWritePerM: 2.5},
		{Name: unpriced, Format: "anthropic", Model: "m", APIKey: "k"},
	} {
		id, err := d.SaveProfile(p)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { d.Exec(`DELETE FROM llm_profiles WHERE id=$1`, id) })
	}
	return priced, unpriced
}

func assertCost(t *testing.T, got *float64, want float64) {
	t.Helper()
	if got == nil {
		t.Fatalf("cost=nil, want %.2f", want)
	}
	if math.Abs(*got-want) > 1e-9 {
		t.Fatalf("cost=%.4f, want %.2f", *got, want)
	}
}

// InputTokens already includes the cache read and cache write subsets, so only
// the remainder is billed at the input price.
func TestCostSeparatesFreshReadAndWriteBuckets(t *testing.T) {
	d, err := Open(testDSN(t))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { d.Close() })
	priced, unpriced := costProfiles(t, d)
	// Every case adds 100k output tokens: 0.1 × 4.00 = 0.40.
	for _, tc := range []struct {
		name            string
		in, read, write int
		want            float64
	}{
		{"fresh", 1_000_000, 0, 0, 2.40},                          // 1M×2.00 + 0.40
		{"read_only", 1_000_000, 1_000_000, 0, 0.60},              // 0 fresh + 1M×0.20 + 0.40
		{"write_only", 1_000_000, 0, 1_000_000, 2.90},             // 0 fresh + 1M×2.50 + 0.40
		{"mixed", 1_000_000, 200_000, 300_000, 2.19},              // 500k×2.00 + 200k×0.20 + 300k×2.50 + 0.40
		{"inconsistent_gateway", 100_000, 200_000, 300_000, 1.19}, // fresh clamped to 0 + 0.04 + 0.75 + 0.40
	} {
		t.Run(tc.name, func(t *testing.T) {
			out := []ProfileUsage{
				{ProfileName: priced, InputTokens: tc.in, CacheReadTokens: tc.read, CacheWriteTokens: tc.write, OutputTokens: 100_000},
				{ProfileName: unpriced, InputTokens: tc.in, CacheReadTokens: tc.read, CacheWriteTokens: tc.write, OutputTokens: 100_000},
				{ProfileName: "t-cost-unknown-profile", InputTokens: tc.in, OutputTokens: 100_000},
			}
			if err := applyCostEur(d, out); err != nil {
				t.Fatal(err)
			}
			assertCost(t, out[0].CostEur, tc.want)
			if out[1].CostEur != nil || out[2].CostEur != nil {
				t.Fatalf("unpriced usage got a cost: %v %v", out[1].CostEur, out[2].CostEur)
			}
		})
	}
}

// Several ledger rows of one profile are summed before pricing; with no clamp
// involved the profile cost equals the sum of the per-row costs.
func TestUsageByProfileCostAggregatesRows(t *testing.T) {
	d, err := Open(testDSN(t))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { d.Close() })
	priced, unpriced := costProfiles(t, d)
	t.Cleanup(func() { d.Exec(`DELETE FROM llm_usage WHERE profile_name IN ($1,$2)`, priced, unpriced) })
	rows := []LLMUsage{
		// fresh 400k×2.00 + 200k×0.20 + 40k×4.00 = 0.80 + 0.04 + 0.16 = 1.00
		{InputTokens: 600_000, CacheRead: 200_000, OutputTokens: 40_000},
		// fresh 100k×2.00 + 300k×2.50 + 60k×4.00 = 0.20 + 0.75 + 0.24 = 1.19
		{InputTokens: 400_000, CacheWrite: 300_000, OutputTokens: 60_000},
	}
	for _, profile := range []string{priced, unpriced} {
		for _, r := range rows {
			r.ProfileName, r.Model, r.Status = profile, "m", "ok"
			if err := d.InsertLLMUsage(&r); err != nil {
				t.Fatal(err)
			}
		}
	}
	usage, err := d.UsageByProfile()
	if err != nil {
		t.Fatal(err)
	}
	found := 0
	for _, p := range usage {
		switch p.ProfileName {
		case priced:
			found++
			if p.Calls != 2 || p.InputTokens != 1_000_000 || p.CacheReadTokens != 200_000 || p.CacheWriteTokens != 300_000 || p.OutputTokens != 100_000 {
				t.Fatalf("aggregate %+v", p)
			}
			assertCost(t, p.CostEur, 2.19) // = 1.00 + 1.19, the mixed case
		case unpriced:
			found++
			if p.Calls != 2 || p.CostEur != nil {
				t.Fatalf("unpriced aggregate %+v", p)
			}
		}
	}
	if found != 2 {
		t.Fatalf("profiles missing from UsageByProfile: found %d of 2", found)
	}
}

func TestRollupModelTokenStatsAndSumModelCosts(t *testing.T) {
	byName := map[string]profilePrices{
		"ml4-main":  {in: 0.60, outp: 1.79, cr: 0.06},
		"ds-worker": {in: 0.26, outp: 1.02, cr: 0.006},
		"unpriced":  {},
	}
	byModel := map[string]profilePrices{
		"mistral-large-4": {in: 0.60, outp: 1.79, cr: 0.06},
	}

	raw := []modelProfileUsage{
		// 1M total input incl. 500k cached → 500k fresh*0.60 + 500k*0.06 + 100k*1.79 = 0.30 + 0.03 + 0.179 = 0.509
		{Model: "mistral-large-4", ProfileName: "ml4-main", Calls: 3, InputTokens: 1_000_000, CacheReadTokens: 500_000, OutputTokens: 100_000},
		// Renamed/deleted profile falls back to byModel for mistral-large-4: 1M fresh*0.60 = 0.60
		{Model: "mistral-large-4", ProfileName: "deleted-profile", Calls: 1, InputTokens: 1_000_000},
		// DeepSeek priced by profile: 500k fresh*0.26 + 500k*0.006 + 100k*1.02 = 0.13 + 0.003 + 0.102 = 0.235
		{Model: "deepseek-v4-1-flash-1017", ProfileName: "ds-worker", Calls: 2, InputTokens: 1_000_000, CacheReadTokens: 500_000, OutputTokens: 100_000},
		// Unpriced model stays nil
		{Model: "unknown-model", ProfileName: "unpriced", Calls: 1, InputTokens: 100_000, OutputTokens: 10_000},
	}

	got := rollupModelTokenStats(raw, byName, byModel)
	if len(got) != 3 {
		t.Fatalf("len(got) = %d, want 3", len(got))
	}
	if got[0].Model != "mistral-large-4" || got[0].Calls != 4 {
		t.Fatalf("first model = %+v, want mistral-large-4 with 4 calls", got[0])
	}
	assertCost(t, got[0].CostEur, 1.109)
	if got[1].Model != "deepseek-v4-1-flash-1017" || got[1].Calls != 2 {
		t.Fatalf("second model = %+v, want deepseek-v4-1-flash-1017", got[1])
	}
	assertCost(t, got[1].CostEur, 0.235)
	if got[2].Model != "unknown-model" || got[2].CostEur != nil {
		t.Fatalf("unpriced model = %+v, want nil CostEur", got[2])
	}

	totalCost := sumModelCosts(got)
	assertCost(t, totalCost, 1.344)

	if sumModelCosts([]ModelTokenStat{{Model: "x"}}) != nil {
		t.Fatal("expected nil total cost when no model is priced")
	}
}

func TestTokenByModelAndTaskCostEurPG(t *testing.T) {
	d, err := Open(testDSN(t))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { d.Close() })
	priced, unpriced := costProfiles(t, d)
	taskID := fmt.Sprintf("cost-task-%d", time.Now().UnixNano())
	t.Cleanup(func() { d.Exec(`DELETE FROM llm_usage WHERE task_id=$1`, taskID) })

	for _, r := range []LLMUsage{
		{TaskID: taskID, Model: "m", ProfileName: priced, InputTokens: 600_000, CacheRead: 200_000, OutputTokens: 40_000, Status: "ok"},
		{TaskID: taskID, Model: "other", ProfileName: unpriced, InputTokens: 100_000, OutputTokens: 10_000, Status: "ok"},
	} {
		if err := d.InsertLLMUsage(&r); err != nil {
			t.Fatal(err)
		}
	}

	models, err := d.TokenByModel(taskID)
	if err != nil {
		t.Fatal(err)
	}
	if len(models) != 2 {
		t.Fatalf("models = %+v, want 2", models)
	}
	assertCost(t, models[0].CostEur, 1.00)
	if models[1].CostEur != nil {
		t.Fatalf("unpriced model got cost %v", models[1].CostEur)
	}
	taskCost, err := d.TaskCostEur(taskID)
	if err != nil {
		t.Fatal(err)
	}
	assertCost(t, taskCost, 1.00)
}
