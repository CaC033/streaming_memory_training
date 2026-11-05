## Question-answer TTT write repair (lvb_ttt2.py / analyze_ttt2.py, results/lvb_ttt2; 26 videos = every third LVBench video, 387 q; other-video control on 20 videos / 299 q; 2026-10-25)
Same captions and self-QA as lvb_ttt; store = most-used tokens from results/ucache (up to 8192). Store alone 0.509 (387 q), window 0.406.
On the 299 q with the control (store 0.498): own / other-video LoRA and the two pre-registered checks (no damage: other - store >= -0.01; content: own - other >= +0.03):
- online, MLP + attention, letter targets: 0.488 / 0.465; no damage -0.033 [-0.093, +0.025] FAIL; content +0.023 [-0.050, +0.092] FAIL.
- online, MLP only, letter targets: 0.478 / 0.498; no damage +0.000 pass; content -0.020 [-0.092, +0.054] FAIL.
- online, MLP only, answer-text targets: 0.518 / 0.492; no damage -0.007 pass; content +0.027 [-0.051, +0.107] FAIL (point estimate below +0.03, CI includes 0). Answer entropy 0.60 (others 0.30-0.35).
- offline 2 epochs, MLP + attention, letter targets: 0.508 / 0.495; no damage -0.003 pass; content +0.013 [-0.043, +0.073] FAIL.
Verdict: the repairs remove the damage (three of four pass the no-damage check) but none shows video-specific content; more than two variants fail the content criterion, so this line stops. Caveat: 20 videos give CIs of about +/-0.07, so an effect of +0.03 cannot be excluded; the full 76-video run (lvb_ttt) gave own - other +0.015 [-0.021, +0.053].
Training loss first / last (mean per video): 1.92 / 0.92, 1.99 / 0.83, 2.77 / 1.56, 1.95 / 0.43; 210-260 s per variant per video.
