"""Arnés del exp. 12 (ver PROTOCOL.md): el del exp. 11 sin cambios, con el LLM "qwen" y los sandboxes en /tmp/wsp12.

  python harness12.py prepare TASK SEED
  python harness12.py prompt  TASK SEED IT      -> escribe el prompt en el sandbox (prompt_iterIT.md)
  python harness12.py check   TASK SEED IT
  python harness12.py status
"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "11_generality"))
import harness11 as H11                                               # noqa: E402

H11.RUNS = "/tmp/wsp12"
LLM = "qwen"


def final_net_path(task, seed, root=H11.RUNS):
    return H11.final_net_path(task, LLM, seed, root)


if __name__ == "__main__":
    c = sys.argv[1]
    os.makedirs(H11.RUNS, exist_ok=True)
    if c == "status":
        for x in sorted(os.listdir(H11.RUNS)):
            d = os.path.join(H11.RUNS, x)
            print(x, [json.load(open(os.path.join(d, f)))["status"] for f in sorted(os.listdir(d)) if f.startswith("check")])
    else:
        task, seed = sys.argv[2], int(sys.argv[3])
        if c == "prepare":
            H11.prepare(task, LLM, seed)
        elif c == "prompt":
            it = int(sys.argv[4]); p = H11.prompt(task, LLM, seed, it)
            open(os.path.join(H11.sb(task, LLM, seed), f"prompt_iter{it}.md"), "w").write(p); print(p)
        elif c == "check":
            H11.check(task, LLM, seed, int(sys.argv[4]))
