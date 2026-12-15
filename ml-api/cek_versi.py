import re, sys

path = sys.argv[1]
data = open(path, "rb").read()
print(re.findall(rb"_sklearn_version.{0,20}", data)[:2])