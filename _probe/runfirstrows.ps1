$targets = @(
  @{ r='wdndev/webnovel-chinese'; c='default'; s='train' },
  @{ r='chenrm/webnovel-boluobao'; c='default'; s='train' },
  @{ r='0xDing/wikipedia-cn-20230720-filtered'; c='default'; s='train' },
  @{ r='wikimedia/wikipedia'; c='20231101.zh'; s='train' },
  @{ r='lars1234/baidu-baike-dataset'; c='default'; s='train' },
  @{ r='wangrui6/Zhihu-KOL'; c='default'; s='train' },
  @{ r='gujilab/chinese-classical-corpus'; c='default'; s='train' },
  @{ r='ticoAg/Chinese-medical-dialogue'; c='default'; s='train' },
  @{ r='FreedomIntelligence/huatuo_encyclopedia_qa'; c='default'; s='train' },
  @{ r='twang2218/chinese-law-and-regulations'; c='default'; s='train' },
  @{ r='wormtooth/MNBVC-judgment'; c='default'; s='train' },
  @{ r='Helsinki-NLP/opus-100'; c='en-zh'; s='train' },
  @{ r='feilongfl/ChineseNewsSummaryDaily'; c='default'; s='train' },
  @{ r='richarddzh/chinese-small-lm-corpus'; c='default'; s='train' },
  @{ r='erhwenkuo/pretrain-chinese-zhtw'; c='default'; s='train' },
  @{ r='Tongjilibo/THUCNews'; c='default'; s='train' },
  @{ r='RainPPR/china-textbook-2021-hf'; c='default'; s='train' },
  @{ r='m-a-p/COIG-CQIA'; c='default'; s='train' },
  @{ r='zhangqiaobit/chinese_poetrys'; c='default'; s='train' },
  @{ r='byj233/ChinesePoetryLibrary'; c='default'; s='train' },
  @{ r='shaw/dmtet'; c='default'; s='train' }
)
foreach ($t in $targets) {
  & "D:\my_projects\Training-a-transformer-from-scratch\_probe\firstrows.ps1" -Repo $t.r -Config $t.c -Split $t.s -Rows 1
  ""
}
