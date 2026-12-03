# Ghidra Script (PyGhidra / Python 3): Clean the current function using Behaviour-Verified Inkling-2-Mini (or any OAI server).
# Drop into ~/ghidra_scripts/ and run from Ghidra Script Manager while cursor is inside any function!
#@category DecompRL
#@menupath Tools.DecompRL.Clean Current Function

import difflib
import json
import os
import urllib.request

from ghidra.app.decompiler import DecompInterface

BASE_URL = os.environ.get(
    "DECOMP_RL_BASE_URL",
    "https://tinker.thinkingmachines.dev/services/tinker-prod/oai/api/v1",
)
MODEL_ID = os.environ.get(
    "DECOMP_RL_MODEL",
    "thinkingmachines/Inkling-2-Mini:peft:65536:free",
)
API_KEY = os.environ.get("TINKER_API_KEY", "")


def call_oai_chat(ghidra_c, signature):
    payload = {
        "model": MODEL_ID,
        "temperature": 0.0,
        "max_tokens": 1280,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are an expert C reverse engineer. Rewrite the Ghidra pseudo-C into clean, "
                    "idiomatic, compilable C preserving exact binary behavior without inventing structs, "
                    "fields, callees, or defensive guards. Output ONLY one ```c ... ``` code block."
                ),
            },
            {
                "role": "user",
                "content": "Target signature: " + signature + "\n\nGhidra pseudo-C:\n```c\n" + ghidra_c + "\n```",
            },
        ],
    }
    req = urllib.request.Request(
        BASE_URL.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": "Bearer " + API_KEY,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def run():
    fn = getFunctionContaining(currentAddress)
    if fn is None:
        println("DecompRL: Move cursor inside a function first.")
        return

    ifc = DecompInterface()
    ifc.openProgram(currentProgram)
    try:
        res = ifc.decompileFunction(fn, 30, monitor)
        ghidra_c = res.getDecompiledFunction().getC()
        sig = fn.getPrototypeString(False, False)
    finally:
        ifc.dispose()

    println("=== DecompRL: Sending " + fn.getName() + " to " + MODEL_ID + " ===")
    clean = call_oai_chat(ghidra_c, sig)
    println("\n--- CLEANED C ---\n" + clean)
    diff = "\n".join(difflib.unified_diff(ghidra_c.splitlines(), clean.splitlines(), "ghidra", "cleaned", lineterm=""))
    println("\n--- DIFF ---\n" + diff)


if __name__ == "__main__":
    run()
