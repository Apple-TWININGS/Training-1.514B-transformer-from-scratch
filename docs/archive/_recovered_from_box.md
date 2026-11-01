# 从租用机器取回的文件（不是原版，来源见下）

> ⚠️ **这一份必须当成「同名副本」，不是原版。**
> 2026-10-12，一个子代理在 `D:\my_projects\_dsh_gpu` 里用 `Name -like "_*"`
> 做清理，误删 1,095 个既有文件（`Remove-Item -Force`，绕过回收站）。
> 本地无卷影副本、无还原点、目录不是 git 仓库、回收站里没有它们。
> 这 34 个是**唯一还能拿回来的**：在 A800 机器上按文件名搜到了同名副本。
> **名字相同不代表内容相同** —— 盒子上的可能是更旧或更新的版本。
> 每个文件的 md5 与盒子 mtime 都在下面，取用前请自行判断版本。

- 取回时间：2026-10-12
- 盒子：`ssh -p 15553 root@connect.nma1.seetacloud.com`
- 打包：`/root/autodl-tmp/_recover34/recover34.tar.gz`（60,850 B，md5 `56dcfd68c0ec73e4f1d0fa90ace82196`）
- 清单：`_recover34_manifest.tsv`（md5 `298f5b581f6d5582b520f65f0544fb6d`）
- 本地另存一份按盒子相对路径：`_recovered_from_box/`
- md5 全量校验：**34 / 34 通过**

| 文件 | 字节 | md5 | 盒子 mtime | 盒子路径 |
|---|---:|---|---|---|
| `_diag_bpe2.py` | 1,357 | `eb73381102136299a7e66fe125f96ca3` | 2026-10-10 03:41:25 | `autodl-tmp/Training-a-transformer-from-scratch/_diag_bpe2.py` |
| `_diag_bpe3.py` | 2,483 | `14e592d32bbed24b6e04d4ebb4a07fb7` | 2026-10-10 03:41:48 | `autodl-tmp/Training-a-transformer-from-scratch/_diag_bpe3.py` |
| `_diag_bpe4.py` | 2,213 | `c0274aebf1320edf366ce95cd60c8de0` | 2026-10-10 03:44:30 | `autodl-tmp/Training-a-transformer-from-scratch/_diag_bpe4.py` |
| `_diag_bpe5.py` | 2,141 | `f4376f3b375a988d0b0053527ee174ce` | 2026-10-10 03:47:47 | `autodl-tmp/Training-a-transformer-from-scratch/_diag_bpe5.py` |
| `_diag_bpe_bytes.py` | 4,104 | `523dd3dc17b7e56a6886777a8c9c8b8e` | 2026-10-10 03:16:48 | `autodl-tmp/Training-a-transformer-from-scratch/_diag_bpe_bytes.py` |
| `_distill_exams.py` | 8,842 | `efbf5d83b6684e99ab5bdc83f88c0097` | 2026-10-12 14:20:30 | `autodl-tmp/_distill_exams.py` |
| `_epochs.py` | 3,758 | `22fa87132a319e3790423b1d0b3844f1` | 2026-10-11 05:28:29 | `autodl-tmp/Training-a-transformer-from-scratch/_epochs.py` |
| `_eval_school.py` | 4,614 | `1e5a6678421a9074b064eb38054265d2` | 2026-10-12 14:00:28 | `autodl-tmp/_eval_school.py` |
| `_eval_sft250m.py` | 38,265 | `a7633cb1a23ea611b9992bcb5c1abdea` | 2026-10-11 20:59:12 | `autodl-tmp/Training-a-transformer-from-scratch/_eval_sft250m.py` |
| `_final.py` | 4,576 | `2f4af1aec28c7a222b37d04e536f7577` | 2026-10-07 01:03:12 | `autodl-tmp/sft-lr15/_final.py` |
| `_know_probe.py` | 3,641 | `5806b8143f19154d001399d138222eee` | 2026-10-10 09:19:29 | `autodl-tmp/Training-a-transformer-from-scratch/_know_probe.py` |
| `_ladder_any.py` | 5,339 | `09a52b4e3aa59149cd36b8ede79c44b6` | 2026-10-12 05:04:19 | `autodl-tmp/_ladder_any.py` |
| `_last.py` | 2,464 | `d276df907e661c4090274b954ea9fa61` | 2026-10-07 01:03:52 | `autodl-tmp/sft-lr15/_last.py` |
| `_lrprobe.sh` | 3,863 | `e54029add03af49064f2429ef1005426` | 2026-10-05 05:15:16 | `autodl-tmp/sft-bulk/_lrprobe.sh` |
| `_patrol_sample.sh` | 2,272 | `66721bc1c005b3450930077a239c9bde` | 2026-10-11 05:07:53 | `autodl-tmp/_patrol_sample.sh` |
| `_peak.sh` | 394 | `5017c7825f02b9d79ba5602e726b3377` | 2026-10-07 00:41:15 | `autodl-tmp/sft-lr15/_peak.sh` |
| `_probe_final.sh` | 1,166 | `9bf0f8e45a0582224417ef015e874c3f` | 2026-10-12 05:05:23 | `autodl-tmp/_probe_final.sh` |
| `_probe_user6.py` | 2,102 | `be889c6ea043ed04934e51d893fd4656` | 2026-10-10 03:36:29 | `autodl-tmp/Training-a-transformer-from-scratch/_probe_user6.py` |
| `_punct_probe.py` | 3,324 | `f58bae8918a8629bc7c3174890253b0d` | 2026-10-10 09:21:27 | `autodl-tmp/Training-a-transformer-from-scratch/_punct_probe.py` |
| `_qa10_probe.py` | 5,313 | `10433ca2a2394c782490eb792e37faa5` | 2026-10-05 02:22:49 | `autodl-tmp/Training-a-transformer-from-scratch/_qa10_probe.py` |
| `_qa10_seeds.py` | 2,828 | `4ff78165afb76cf232cef5244165a85e` | 2026-10-05 02:24:06 | `autodl-tmp/Training-a-transformer-from-scratch/_qa10_seeds.py` |
| `_read_talk.py` | 2,447 | `245078fbfcf30a34a62ea29962c17e2f` | 2026-10-07 01:02:13 | `autodl-tmp/sft-lr15/_read_talk.py` |
| `_regen_remote_table.sh` | 829 | `b1970e39b2acbac391356261706c7d5a` | 2026-10-04 21:20:13 | `autodl-tmp/_regen_remote_table.sh` |
| `_sft_xl_v0.sh` | 7,291 | `66aa2cc077ccf3bcba842b213922a3b3` | 2026-10-12 04:28:29 | `autodl-tmp/_sft_xl_v0.sh` |
| `_sft_xl_v1.sh` | 6,773 | `2307d94906d7c1b3ee17d24bf5e85d5c` | 2026-10-12 07:41:35 | `autodl-tmp/_sft_xl_v1.sh` |
| `_sft_xl_v1lr.sh` | 5,929 | `63c750e808098e59790c0b501a7d7360` | 2026-10-12 08:07:07 | `autodl-tmp/_sft_xl_v1lr.sh` |
| `_sft_xl_v2.sh` | 6,242 | `897d7ff8be70af24292ce9f3ec574505` | 2026-10-12 11:30:37 | `autodl-tmp/_sft_xl_v2.sh` |
| `_sft_xl_v3.sh` | 11,221 | `e44a98fb7d0ab892e3b90b69eba50f98` | 2026-10-12 14:32:37 | `autodl-tmp/_sft_xl_v3.sh` |
| `_sig.py` | 2,469 | `786b9b1dd20f8853e1c12972f3039175` | 2026-10-07 01:08:04 | `autodl-tmp/sft-lr15/_sig.py` |
| `_ta_read.py` | 4,974 | `2c1f889d2dced6cd800871408f5d21bf` | 2026-10-07 02:50:06 | `autodl-tmp/sft-eos-a15/_ta_read.py` |
| `_tb_eval.py` | 1,249 | `e67a300768205a364ca5ecb66f0321ed` | 2026-10-07 02:31:37 | `autodl-tmp/sft-eos/_tb_eval.py` |
| `_tb_read.py` | 6,005 | `824279f870658aae6da15f7b45ad206c` | 2026-10-07 02:35:01 | `autodl-tmp/sft-eos/_tb_read.py` |
| `_test_wait_r29_box.py` | 4,525 | `df3e8b16b32d65caddcdba9ad2cd45af` | 2026-10-11 21:41:50 | `autodl-tmp/_test_wait_r29_box.py` |
| `_xl_make_init.py` | 5,963 | `8b8d9e3e0b25ec53d60a76182971b91d` | 2026-10-12 04:25:14 | `autodl-tmp/_xl_make_init.py` |

## 仍未找回的（1,061 个）

完整名单见 `_deleted_list.txt`。已逐个确认**盒子上也没有**的、
看起来最不可再生的几个：

- `_k12_REPORT.md`、`_k12_gen_RULES.md`、`_k12_out_manifest.json`
- `_eos_stop_rules_sft_A15.json`（及 cont / cont_eos 变体）
- `_sft250m_ladder*.sh`、`_launch_ladder*.sh` —— **31 轮 250M 阶梯的确切配方**
- `_verify_*.txt` 系列验证报告

幸运的是这几样都有替代记录：`XL_STATUS.md`（184 KB，逐轮交接日志）、
`docs/persona-line.md`、`research/results/persona-line/STATUS.md`，
以及仓库里已提交的 9 个生产者脚本。

