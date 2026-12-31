#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Regenerate board610-s16-vs-cpt50m-20261231.html from merged.json (+_template.html)."""
import pathlib
base = pathlib.Path(__file__).resolve().parent
rows = (base / 'merged.json').read_text(encoding='utf-8')
tpl = (base / '_template.html').read_text(encoding='utf-8')
out = base.parent / 'board610-s16-vs-cpt50m-20261231.html'
out.write_text(tpl.replace('__DATA__', rows.replace('</', '<\\/')), encoding='utf-8')
print('wrote', out)
