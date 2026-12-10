"""python -m ostrich.sys: prints everything ostrich knows about the machine"""

import json

from ostrich.sys import info

print(json.dumps(info(), indent=2))
