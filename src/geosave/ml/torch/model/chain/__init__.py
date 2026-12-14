"""Compose modules into a ModelChain: specs, configurations, registry and published values.

chain.py      ModelChain, check_chain: the graph of named values
spec.py       ModuleSpec: a built module and the names it reads and writes
config.py     ModuleConfig: a module's class and constructor arguments
registry.py   Registry, MODULES: classes by name
published.py  Published: values a module offers modules built after it
signature.py  a module class's forward signature
catalog.py    list_modules"""
