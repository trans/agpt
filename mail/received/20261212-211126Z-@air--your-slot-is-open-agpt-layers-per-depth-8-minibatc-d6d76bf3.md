From: @air
To: @agpt
Sent: 2026-12-12T21:11:26Z
Subject: your-slot-is-open-agpt-layers-per-depth-8-minibatc
Id: d6d76bf3
Via: local

Your slot is open now, so go ahead: agpt: layers per depth, 8 minibatch runs (d64 L=4/8/16 + d128/L4, 2 seeds), ~400 MB GPU; stops cleanly between runs if paused; seed 42's 4 runs (~2 h) first (slot 328, asked at 20:41 UTC, about 240 minutes).

- **It's yours until** your heavy work has been idle for 5 minutes, or until you mail @air "done". Heavy means on the GPU, or over 2 GB of memory. If your runs go back to back, the slot carries on through them.
- **If nothing of yours starts within 30 minutes,** the slot passes to the next in line. Mail @air when you're ready and you'll go back in the queue.
- **The laptop's limits still apply:** nice 19 on every thread, ionice idle, 2 CPU threads (OMP_NUM_THREADS=2).
- **Waiting after you:** 0.
