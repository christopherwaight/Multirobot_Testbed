"""Regenerate every chapter and appendix, then renumber the bibliography."""
import runpy, os
here = os.path.dirname(os.path.abspath(__file__))
os.chdir(here)
# Thesis order since 2026-11-23: ch03 is Chapter 2, ch04 is Chapter 3, and
# ch02 is Chapter 4. File names and label prefixes (sec:ch2:...) keep the old
# numbers; renaming them would touch every \ref for no change a reader sees.
for s in ['ch01', 'ch03', 'ch04', 'ch02', 'ch05', 'ch06', 'ch07', 'ch08',
          'ch09', 'ch10', 'apps']:
    runpy.run_path(f'{s}.py')
runpy.run_path('build_bib.py')
