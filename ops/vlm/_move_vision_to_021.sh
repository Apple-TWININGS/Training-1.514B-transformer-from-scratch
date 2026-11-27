#!/bin/bash
# 把视觉验收所需材料从 051 经 002 搬到 021（2026-11-27）
set -u
export SSH_ASKPASS=/root/_ask051.sh SSH_ASKPASS_REQUIRE=force
SCP051='-P 15553 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null'
SCP021='-P 13597 -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null'
SRC051=root@36.137.238.251
DST021=root@36.137.238.251
D=/root/autodl-tmp/from051_vision
mkdir -p "$D"
echo "== [$(date '+%F %T')] 1/4 从 051 拉 SigLIP-so400m 权重"
scp $SCP051 -r $SRC051:/root/.cache/huggingface/hub/models--google--siglip-so400m-patch14-384 "$D/" 2>&1 | tail -1
echo "== [$(date '+%F %T')] 2/4 从 051 拉 11 张探测图 + vlm_data 权重"
scp $SCP051 -r $SRC051:/root/autodl-tmp/vlm_probe "$D/vlm_probe" 2>&1 | tail -1
scp $SCP051 $SRC051:/root/autodl-tmp/vlm_data/projector_align100_1126.pt \
    $SRC051:/root/autodl-tmp/vlm_data/projector_align93_1126.pt \
    $SRC051:/root/autodl-tmp/vlm_data/projector_scene_1126.pt \
    $SRC051:/root/autodl-tmp/vlm_data/projector_vsft_1126.pt \
    $SRC051:/root/autodl-tmp/vlm_data/lora_vsft_1126.pt "$D/" 2>&1 | tail -1
echo "== [$(date '+%F %T')] 3/4 推给 021：SigLIP 缓存 + vlm_data + vlm_probe + landmark"
ssh $SCP021 $DST021 "mkdir -p /root/.cache/huggingface/hub /root/autodl-tmp/vlm_data /root/autodl-tmp/vlm_scene 2>/dev/null" >/dev/null 2>&1 || true
scp $SCP021 -r "$D/models--google--siglip-so400m-patch14-384" $DST021:/root/.cache/huggingface/hub/ 2>&1 | tail -1
scp $SCP021 -r "$D/vlm_probe" $DST021:/root/autodl-tmp/ 2>&1 | tail -1
scp $SCP021 "$D"/*.pt $DST021:/root/autodl-tmp/vlm_data/ 2>&1 | tail -1
scp $SCP021 -r /root/autodl-tmp/from051/vlm_scene/landmark $DST021:/root/autodl-tmp/vlm_scene/ 2>&1 | tail -1
echo "== [$(date '+%F %T')] 4/4 完成"
echo VISION_MOVE_DONE
