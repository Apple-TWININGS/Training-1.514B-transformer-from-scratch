"""Run a local python script on 002 via paramiko: python rpy.py <local.py> [args...]"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ssh002

local = sys.argv[1]
remote = "/root/autodl-tmp/corpus-knowledge-cpt/_enc_build/" + os.path.basename(local)
ssh002.put(local, remote)
cmd = "/root/miniconda3/bin/python " + remote + " " + " ".join("'" + a.replace("'", "'\\''") + "'" for a in sys.argv[2:])
rc, out, err = ssh002.run(cmd)
sys.exit(rc)
