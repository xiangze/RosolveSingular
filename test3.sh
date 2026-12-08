  python3 -c "import runpy; runpy.run_module('rlct.closers.core_cap', run_name='__main__')"
  python3 -m exp.verify_resolution --selfcheck
  python3 -m exp.invariance_tests --selfcheck