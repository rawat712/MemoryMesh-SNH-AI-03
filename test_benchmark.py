from llm_adapter import HybridLLMClient
from memory_mesh import MemoryMesh


def run_benchmark():
    client = HybridLLMClient(provider="auto")
    mesh = MemoryMesh(llm_client=client)
    print(f"Running MemoryMesh Contradiction Benchmark (Mode: {client.mode})...\n")

    scenarios = [
        ("Server A runs Python 3.10 in production.", "devops_bot", 0.90, "COEXIST"),
        ("Server A migrated to Python 3.12 in production.", "devops_bot", 0.95, "REPLACE"),
        ("Server A uses Python 3.10 in staging.", "staging_ci", 0.88, "COEXIST"),
        ("Server A runs Python 2.7 in production.", "random_user", 0.20, "REJECT"),
        ("Server A migrated to Python 3.12 in production.", "devops_bot", 0.95, "REJECT"),
        ("Service Billing depends on Server A.", "arch_docs", 0.92, "COEXIST"),
    ]

    passed = 0
    for idx, (text, src, trust, expected) in enumerate(scenarios, 1):
        res = mesh.ingest(text, source=src, trust_score=trust)
        actual = res["status"]
        ok = actual == expected
        passed += int(ok)
        print(f"[{idx}] {'PASS' if ok else 'FAIL'} | Expected: {expected:<7} | Got: {actual:<7} | Input: {text}")
        print(f"    Reason: {res['decision']['reason']}\n")

    active_prod = mesh.query("Python version on Server A", include_historical=False, context_filter="production")
    all_prod = mesh.query("Python version on Server A", include_historical=True, context_filter="production")

    print(f"Benchmark Score: {passed}/{len(scenarios)} passed")
    print(f"Active Production Memories for Server A: {len(active_prod)} (Expected 1 -> {active_prod[0]['object_val']})")
    print(f"Total Historical+Active Production Memories: {len(all_prod)} (Expected 2)")


if __name__ == "__main__":
    run_benchmark()
