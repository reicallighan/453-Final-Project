"""Allow ``python -m fea <command>`` (see :mod:`fea.cli`)."""

from fea.cli import main

raise SystemExit(main())
