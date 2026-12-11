Eon OS Spatial Shell — runtime assets
=====================================

Everything in this folder is compiled *into* the executable:

  default.toml  the default configuration (include_str!)
  README.txt    this file (include_str!, shown by the shell's About row)

No asset is loaded from disk at run time. The only optional external file is a
user override named `eon-spatial.toml`, which is read if it exists and ignored
otherwise.
