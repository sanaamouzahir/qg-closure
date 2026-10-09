"""E6b keeper state line (pure python):  GATE_GPU_PENDING CPU_REMAINING VERDICT E6_REMAINING PROD_REMAINING
PROD_REMAINING = the GPU driver's --remaining (pending groups + blocked groups, attempts filter as the driver)."""
import e6b_cpu
import e6b_driver as D
import e6b_paths as P

if __name__ == "__main__":
    gate = D.todo(checks=True, with_blocked=True)
    prod = D.todo(checks=False, with_blocked=True)
    v = P.gate_verdict()
    print(len(gate[0]), e6b_cpu.remaining(), v or "pending", P.e6_remaining(), len(prod[0]) + prod[1])
