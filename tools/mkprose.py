import re

s = open("/home/vector/modelcard.md", encoding="utf-8").read()
s = re.sub(r"^---.*?---", "", s, flags=re.S)
s = re.sub(r"!\[.*?\]\(.*?\)", "", s)
s = s.replace("`", "").replace("*", "").replace("#", "").replace(">", "").replace("|", "")
s = re.sub(r"\n{3,}", "\n\n", s).strip()
open("/home/vector/prose.txt", "w", encoding="utf-8").write(s[:6000])
print(s[:280].replace("\n", " "))
print("chars:", len(s[:6000]))
