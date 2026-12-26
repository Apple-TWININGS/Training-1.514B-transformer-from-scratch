#!/bin/bash
# 把本次会话的诊断/运维脚本打包（只打包明确清单，不碰历史脚本）
set -u
L="_preflight_gate.py _replay_sampler.py _align_loss.py _report_segments.py
_doc_continuity.py _same_step.py _same_step2.py _epoch_audit.py _epoch_audit2.py
_bucket_loss_recent.py _which_profile.py _mask_blackhole.py _profile_epochs.py
_mdmath_audit.py _mask_align.py _stale_weights.py _stage_weights.py
_archiver_once.py _extract_model.py _test_guard.py _verify_maskpatch.py
_test_fastforward.py _test_prefetch_tag.py _prove_ckpt.py _check_newshard.py
_clean_qa_v2.py _verify_clean.py _qa_meta_audit.py _qa_token_share.py
_code_compare.py _code_noncode.py _diag_qa_raw.py _rep_check.py _rebuild_trend.py
_verify_template.py _show_dupblocks.py _verify_crossclaim.py _zero_weight_check.py
_check_cfg002.py _gen_v1417.py _fix_config.py _post_apply_check.py
_apply_v1417.sh _do_swap.sh _final_restart.sh _relaunch.sh _start_monitor.sh
_restart_monitor.sh _rep_monitor.sh _watcher.py _restart_precheck.sh _stop_train.sh"
cd ${HOME} || exit 1
GOOD=""
MISS=""
for f in $L; do
  if [ -f "${HOME}/$f" ]; then GOOD="$GOOD $f"; else MISS="$MISS $f"; fi
done
echo "存在 $(echo $GOOD | wc -w) 个 · 缺失：$MISS"
tar -czf ${HOME}/_diag_dump.tgz $GOOD
echo "打包 $(stat -c %s ${HOME}/_diag_dump.tgz) 字节"
echo "--- 包内含凭据的文件（应在本地被排除）---"
for f in $GOOD; do
  if grep -qiE 'seetacloud|connect\.nma|connect\.bjb|paramiko|password\s*=|pwd\s*=' "${HOME}/$f"; then
    echo "  WARN $f"
  fi
done
echo "--- 完成 ---"
