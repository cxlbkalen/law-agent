#!/bin/bash
N="$1"
REPLACE="$2"
P=$(printf "%02d" "$N")
cd "D:/LCA/docs/ppt_legal_agent" || exit 1
IDX=$((10#$N - 1))
echo "=== 写入第 $N 页 ==="
if [ -n "$REPLACE" ]; then
  slidep upsert-dsl "法律咨询Agent-答辩展示.pptx" --dsl-file "slides/${P}.slide" --page-index "$REPLACE" --project-dir "." 2>&1 | tail -1
else
  slidep upsert-dsl "法律咨询Agent-答辩展示.pptx" --dsl-file "slides/${P}.slide" --project-dir "." 2>&1 | tail -1
fi
echo "=== 检查第 $N 页 (index $IDX) ==="
slidep lint "法律咨询Agent-答辩展示.pptx" --dsl-file "slides/${P}.slide" --page-index "$IDX" --project-dir "." 2>&1 | tail -1
