# -*- coding: utf-8 -*-
"""检索前的地区判断：这个问题需不需要用户提供案发地？

为什么必须在检索前判断（而不是检索后）：
  检索后再看"池子里有没有地方条例"是行不通的。30 题实测，池内地方性法规覆盖
  ≥3 个行政区域的有 30/30（100%）——机动车闯红灯那题池里躺了 14 个省的道交条例，
  电梯广告 11 个。拿到池子再判断，等于每题都要追问一遍。

  所以判据只能来自问题本身：**事项属于哪一类** + **问的是规则还是数额**。

两个维度（缺一不可）：

  ① 事项维度 —— 国家层面有没有给出实体规则
     · 有了才叫"全国统一"。供热、养犬、垃圾分类在国家层面没有统一立法，
       室温标准、限养只数、分类桶色全由地方条例定，不给地区就答不了。
     · 消费者权益看着地方条例很多（69 部），但那些都是实施性的，
       三倍赔偿的核心规则抄的是《消费者权益保护法》第 55 条 → 答案不依赖地方。
       光看"地方法规部数"会误判，必须看国家法供给的是实体规则还是空壳。

  ② 提问维度 —— 同一事项，问法不同答案性质也不同
     · "上班途中被车撞算不算工伤" → 全国统一（《工伤保险条例》14 条），不问地区
     · "工伤十级伤残能赔多少钱"   → 各省标准不同（一次性工伤医疗补助金由省级定），必须问
     所以每个事项有两个档位：need（问规则）和 need_std（问数额/标准）。

三档结论：
  required 必须给地区，否则只能答国家原则
  optional 能答，但具体标准会因地区而异，问一下更准
  none     全国统一，不要打扰用户
"""
from dataclasses import dataclass, field

# 问"多少/几倍/几天/标准"这类需要具体数值的措辞。
# 注意不要把"哪些"算进来——"要交哪些税"问的是税种清单，全国统一。
STANDARD_CUES = (
    "多少", "几倍", "几天", "几年", "几个月", "多少钱", "多久",
    "标准", "比例", "上限", "下限", "限额", "额度", "幅度",
    "一平米", "每平米", "每月", "每年", "一天", "一个月",
    "罚多少", "赔多少", "补偿多少", "能赔", "能拿", "给多少",
    # 问计算方式，实质也是在问"按哪里的基数算"，等价于问数额。
    # 「交通事故死亡赔偿金怎么算」各省人均可支配收入不同，必须归到这一档。
    "怎么算", "如何算", "怎么计算", "如何计算", "按什么算", "算下来",
)

# 事项表。
#   need     问规则时的档位
#   need_std 问数额/标准时的档位
#   cues     触发词（都用词组，不用单字，避免"电梯广告"被"电梯"误伤）
#   and_cues 单靠一个词命中不可靠时用的"词对"：两个词同时出现才算命中。
#            口语会说"垃圾**没**分类""树被物业**砍**了"，完整短语永远对不上，
#            但中心词对得上。单字 cue 又太宽（"砍"会命中"砍伤人"），所以用组合。
#   why      给用户看的理由
#   law_hint 该去查哪类规范，用于提示
REGION_TOPICS = [
    # ---------------- required：国家无统一实体规范 ----------------
    dict(id="heating", name="供热采暖", need="required", need_std="required",
         cues=["供暖", "供热", "暖气", "采暖", "室温", "停暖", "热费", "取暖费",
               "热力公司", "地暖"],
         why="国家层面没有统一立法，室温达标线、退费比例、报停手续都由地方供热条例规定",
         law_hint="各市《城市供热管理条例》"),
    dict(id="dog", name="养犬管理", need="required", need_std="required",
         cues=["养狗", "养犬", "遛狗", "狗证", "犬只", "限养", "禁养", "犬牌",
               "大型犬", "烈性犬"],
         why="国家无统一养犬法，限养品种、办证流程、一户可养几只由地方条例规定"
              "（狗咬人的赔偿责任本身是《民法典》第1245条，全国统一）",
         law_hint="各市《养犬管理条例》"),
    dict(id="waste", name="垃圾分类", need="required", need_std="required",
         cues=["垃圾分类", "可回收物", "厨余", "湿垃圾", "干垃圾", "有害垃圾",
               "垃圾桶", "分类投放", "定时定点"],
         and_cues=[("垃圾", "分类"), ("垃圾", "投放")],
         why="《固体废物污染环境防治法》只给原则，分类类别、投放时间、罚则由地方条例定",
         law_hint="各市《生活垃圾分类管理条例》"),
    dict(id="cityscape", name="市容环卫", need="required", need_std="required",
         cues=["市容", "占道", "摆摊", "摊贩", "小广告", "门头", "牌匾", "招牌",
               "环卫", "门前三包", "流动商贩"],
         why="《城市市容和环境卫生管理条例》是行政法规且极简，具体禁止行为与罚则由地方定",
         law_hint="各市《市容和环境卫生管理条例》"),
    dict(id="parking", name="停车管理", need="required", need_std="required",
         cues=["停车费", "停车位", "车位", "停车场", "路边停车", "停车泊位",
               "占道停车", "停车收费"],
         why="停车收费标准、泊位划定、小区车位租售由地方规定（《民法典》第275条只定权属）",
         law_hint="各市《机动车停车场管理条例》"),
    dict(id="gas", name="燃气管理", need="required", need_std="required",
         cues=["燃气", "天然气", "液化气", "煤气", "管道气", "瓶装气", "燃气表"],
         why="《城镇燃气管理条例》只定安全框架，开户、安检周期、收费由地方细则规定",
         law_hint="各市《燃气管理条例》"),
    dict(id="outdoor_ad", name="户外广告", need="required", need_std="required",
         cues=["户外广告", "广告牌", "店招", "霓虹灯", "广告位", "设置广告"],
         why="户外广告的设置许可、禁设区域、期限由地方条例规定",
         law_hint="各市《户外广告设置管理条例》"),
    dict(id="greening", name="城市绿化", need="required", need_std="required",
         cues=["绿化", "树木砍伐", "砍树", "修剪", "绿地", "古树", "移树", "毁绿",
               "树枝", "行道树", "伐树"],
         and_cues=[("树", "砍"), ("树", "伐"), ("树", "移"), ("树", "剪")],
         why="伐移树木的审批、补植标准、罚则由地方绿化条例规定",
         law_hint="各市《城市绿化条例》"),
    dict(id="firework", name="烟花爆竹", need="required", need_std="required",
         cues=["烟花爆竹", "烟花", "鞭炮", "燃放", "禁放", "限放"],
         why="国家只定生产运输安全，禁放/限放区域和时间完全由地方划定",
         law_hint="各市《烟花爆竹燃放管理条例》"),
    dict(id="fume", name="餐饮油烟", need="required", need_std="required",
         cues=["油烟", "餐饮污染", "烧烤", "排烟", "油烟净化"],
         why="油烟排放标准与处罚由地方大气污染防治条例细化，国家法只给原则",
         law_hint="各省《大气污染防治条例》"),
    dict(id="group_rent", name="房屋租赁与群租", need="required", need_std="required",
         cues=["群租", "隔断", "租赁备案", "租房备案", "出租登记", "人均租住",
               "胶囊房", "n+1"],
         why="最小出租单位、人均面积、备案流程由地方房屋租赁管理规定确定",
         law_hint="各市《房屋租赁管理规定》"),
    dict(id="ebike", name="电动自行车", need="required", need_std="required",
         cues=["电动自行车", "电瓶车", "电动车", "充电桩", "飞线充电", "头盔",
               "上牌", "超标车", "楼道充电"],
         why="登记上牌、头盔罚则、禁停区域由地方非机动车管理规定确定"
              "（电池起火的产品责任仍是《民法典》第1202条，全国统一）",
         law_hint="各省《电动自行车管理条例》"),
    dict(id="housing_fund", name="住房公积金", need="required", need_std="required",
         cues=["公积金", "住房公积金", "提取公积金", "公积金贷款"],
         why="缴存比例、贷款额度、提取条件由设区城市公积金管委会定，全国无统一数额",
         law_hint="各市住房公积金管理办法"),
    dict(id="medical_ins", name="医保报销", need="required", need_std="required",
         cues=["医保", "医疗保险", "报销", "起付线", "封顶线", "门诊统筹",
               "大病保险", "医保目录"],
         why="报销比例、起付线、封顶线、目录范围均由统筹地区确定",
         law_hint="各统筹地区医保办法"),
    dict(id="min_wage", name="最低工资", need="required", need_std="required",
         cues=["最低工资", "最低月工资", "小时最低工资"],
         why="最低工资标准由省级人民政府公布，各省数额不同且逐年调整",
         law_hint="各省人社厅最低工资通知"),
    dict(id="maternity", name="产假与生育津贴", need="required", need_std="required",
         cues=["产假", "生育津贴", "护理假", "陪产假", "育儿假", "哺乳假"],
         why="国家法定产假 98 天，各省另有 30–90 天奖励假，天数与津贴计算基数由地方定",
         law_hint="各省《人口与计划生育条例》"),
    dict(id="demolition", name="征收拆迁补偿", need="required", need_std="required",
         cues=["拆迁", "征收补偿", "安置补偿", "补偿标准", "棚改", "征地补偿",
               "安置房", "评估价"],
         why="补偿方式、区位补偿价、安置面积由市县级政府方案确定，国家法只定程序与底线",
         law_hint="各地征收补偿安置方案、《土地管理法》第48条"),
    dict(id="urban_mgmt", name="城市管理执法", need="required", need_std="required",
         cues=["城管", "综合执法", "违法建设", "违章建筑", "违建", "拆违",
               "私搭乱建"],
         why="违建认定与拆除程序由地方城市管理综合执法规定细化",
         law_hint="各市《城市管理综合执法条例》"),
    dict(id="property_fee", name="物业收费", need="required", need_std="required",
         cues=["物业费", "物业收费", "物业服务费", "公摊费", "电梯费", "物业费标准",
               "前期物业费"],
         why="物业服务收费等级与指导价由地方发改/住建部门公布"
              "（小区公共收益归谁是《民法典》第282条，全国统一，不受此条影响）",
         law_hint="各市物业服务收费管理办法"),
    dict(id="elevator", name="既有住宅加装电梯", need="required", need_std="required",
         cues=["加装电梯", "电梯加装", "旧楼装电梯", "电梯改造", "电梯维保",
               "电梯困人", "电梯维修", "老旧小区改造"],
         why="加装电梯的表决比例、补贴标准、审批流程由各市既有住宅加装电梯办法规定"
              "（注意：电梯广告收益归业主是《民法典》第282条，全国统一，"
              "所以本领域的 cues 刻意不含「电梯」二字，避免误伤）",
         law_hint="各市《既有住宅增设电梯管理办法》"),

    # ---------------- optional：国家有规则，地方有细化标准 ----------------
    # 道路交通：责任划分规则完全全国统一（道交法第76条），问"怎么划分"不该追问。
    # 只有问罚款数额时才涉及地方（法定幅度内由省定），且扣分是全国统一的，
    # 所以 need_std 只给 optional —— 温和问一句，不阻塞。
    # 赔偿基数（死亡赔偿金按受诉法院所在地人均收入）由下面的 personal_injury 兜住，
    # 那条是 required，两领域同时命中时取最高档。
    dict(id="traffic", name="道路交通", need="none", need_std="optional",
         cues=["闯红灯", "交通违法", "违章", "罚款", "记分", "扣分", "酒驾", "醉驾",
               "交通事故", "责任划分", "交警", "道路交通事故"],
         why="责任划分与处罚种类全国统一（《道路交通安全法》），罚款具体数额在法定幅度内由地方定",
         law_hint="《道路交通安全法》及其实施条例、各省实施办法"),
    dict(id="safety", name="安全生产", need="optional", need_std="required",
         cues=["安全生产", "生产事故", "工伤事故", "隐患排查", "特种作业"],
         why="企业义务全国统一，事故罚款档次与整改要求由地方细化",
         law_hint="《安全生产法》、各省安全生产条例"),
    dict(id="fire", name="消防", need="optional", need_std="required",
         cues=["消防", "火灾", "灭火器", "疏散通道", "消防验收", "消防通道"],
         why="消防义务全国统一，具体罚则与验收标准由地方消防条例细化",
         law_hint="《消防法》、各省消防条例"),
    dict(id="food", name="食品安全", need="optional", need_std="required",
         cues=["食品安全", "过期食品", "无证经营", "食品添加剂", "小作坊", "摊点",
               "吃出", "异物", "变质", "苍蝇", "钢丝球", "食物中毒", "剩菜"],
         why="十倍赔偿全国统一（《食品安全法》第148条），小作坊与摊贩管理由地方定",
         law_hint="《食品安全法》、各省食品小作坊和摊贩管理条例"),
    dict(id="environment", name="环境与排污", need="optional", need_std="required",
         cues=["排污", "环保", "环评", "排放标准", "污染", "废水", "废气", "噪音",
               "噪声", "太吵", "吵到", "扰民", "异味", "臭气", "电钻", "施工噪声"],
         why="排放标准分级与处罚额度由地方细化，国家法给幅度",
         law_hint="《环境保护法》、各省大气/水污染防治条例"),
    dict(id="work_injury", name="工伤认定与待遇", need="none", need_std="required",
         cues=["工伤", "工伤认定", "十级伤残", "伤残等级", "一次性伤残",
               "工伤待遇", "职业病"],
         why="「算不算工伤」全国统一（《工伤保险条例》第14条）；"
              "「能赔多少钱」中一次性工伤医疗补助金由省级规定 → 问数额时才需要地区",
         law_hint="《工伤保险条例》、各省工伤保险实施办法"),
    dict(id="personal_injury", name="人身损害赔偿", need="none", need_std="required",
         cues=["伤残赔偿金", "死亡赔偿金", "误工费", "护理费", "被扶养人生活费",
               "精神损害抚慰金", "残疾赔偿金"],
         why="赔偿项目全国统一，计算基数按受诉法院所在地上年度居民人均可支配收入 → 只有问数额才需要地区",
         law_hint="《人身损害赔偿司法解释》、各省统计局年度数据"),
    dict(id="consumer", name="消费者权益", need="none", need_std="none",
         cues=["消费者", "假货", "假冒伪劣", "欺诈", "三倍赔偿", "十倍赔偿",
               "七天无理由", "退货", "打赏"],
         why="三倍/十倍赔偿、七天无理由在全国统一（《消费者权益保护法》第24、55条，"
              "《食品安全法》第148条）；地方条例多为实施性规定，不改变赔偿规则",
         law_hint="《消费者权益保护法》《食品安全法》"),
]

# 档位排序，多领域命中时取最高档
_ORDER = {"none": 0, "optional": 1, "required": 2}


@dataclass
class RegionAsk:
    need: str = "none"                   # required / optional / none
    reason: str = ""                     # 为什么这么判（给用户看）
    topics: list = field(default_factory=list)   # 命中的领域 name
    topic_ids: list = field(default_factory=list)
    provided: list = field(default_factory=list)  # 用户已给的地区
    ask: bool = False                    # 是否应该追问
    blocking: bool = False               # 是否属于"不给就答不了"
    by_standard: bool = False            # 是否因为"问数额"才升级的
    question: str = ""                   # 追问话术
    hint: str = ""                       # 还需要什么补充信息
    source: str = "rule"                 # rule / semantic / llm —— 这一判来自哪一层
    score: float = 0.0                   # 语义层的相似度（供排查）


def _hit(text, cues):
    return [c for c in cues if c in text]


def _hit_topic(text, t):
    """返回该领域的命中证据列表；空列表表示未命中。

    先试完整短语（最可靠）。短语全落空时退到词对：两个中心词都在才算命中。
    这一层是必要的——口语的"垃圾没分类""树被物业砍了"永远对不上"垃圾分类""砍树"，
    而单字 cue 又太宽（"砍"会命中"砍伤人"）。词对是唯一能同时满足两者的写法。
    """
    got = _hit(text, t["cues"])
    if got:
        return got
    for pair in t.get("and_cues") or ():
        if all(w in text for w in pair):
            return ["+".join(pair)]
    return []


def judge(query, norm=None, regions=None, laws=None):
    """判断是否需要地区信息。必须在检索之前调用。

    query   用户原句
    norm    规范化后的句子（可选，等价于 query）
    regions 用户已明确提到的地区（来自 query_rewrite.extract_regions）
    laws    用户已点名的法规（点名了地方性法规就不用再问）
    """
    text = (query or "") + " " + (norm or "")
    provided = list(regions or [])

    # 用户直接点名了地方性法规：地区信息已经在句子里了
    law_text = " ".join(laws or [])
    named_local = any(k in law_text for k in ("省", "市", "自治区", "自治州", "县"))

    hits = []
    for t in REGION_TOPICS:
        got = _hit_topic(text, t)
        if got:
            hits.append((t, got))

    ask = RegionAsk(provided=provided)

    if not hits:
        ask.need = "none"
        ask.reason = ("未识别出地方性事项，按全国统一规定检索"
                      "（民法典、国家法律与司法解释在各地区适用一致）")
        ask.ask = False
        return ask

    # 问的是数额/标准吗？
    std_hits = _hit(text, STANDARD_CUES)

    # 多领域命中取最高档
    best, best_lvl = None, -1
    for t, got in hits:
        lvl = _ORDER[t["need_std"] if std_hits else t["need"]]
        if lvl > best_lvl:
            best, best_lvl = t, lvl

    return _build(best, std_hits, provided, named_local,
                  names=[t["name"] for t, _ in hits])


def _build(topic, std_hits, provided, named_local, names=None,
           source="rule", extra=""):
    """把"命中的领域 + 是否问数额"组装成 RegionAsk。

    规则层、语义层、大模型层三条路都走这里，保证追问话术与档位口径完全一致
    ——否则同一类问题会因为判定来源不同而给出不同的追问措辞。
    """
    ask = RegionAsk(provided=list(provided or []))
    is_std = bool(std_hits)
    ask.need = topic["need_std"] if is_std else topic["need"]
    ask.by_standard = is_std and topic["need_std"] != topic["need"]
    ask.topics = list(names or [topic["name"]])
    ask.topic_ids = [topic["id"]]
    ask.source = source

    names_s = "、".join(ask.topics)
    if ask.by_standard:
        ask.reason = (f"涉及{names_s}。「{topic['name']}」的规则本身全国统一，"
                      f"但具体标准／数额由地方确定：{topic['why']}。"
                      f"触发词「{std_hits[0]}」")
    else:
        ask.reason = f"涉及{names_s}。{topic['why']}"
    if extra:
        ask.reason += extra
    ask.hint = f"建议核查：{topic['law_hint']}"

    # 已给地区 or 已点名地方法规 → 不再追问，但保留判定结果供过滤用
    if provided or named_local:
        ask.ask = False
        ask.blocking = False
        if provided:
            ask.reason += f"（用户已指明{'、'.join(provided)}，按当地规定检索）"
        return ask

    if ask.need == "required":
        ask.ask = True
        ask.blocking = True
        ask.question = (
            f"这个问题适用地方规定，各省/市不一样（{topic['law_hint']}）。"
            f"请告诉我**案发地（省或市）**，我按当地条例回答。"
            f"如果不方便提供，我只能给出国家层面的原则性规定。")
    elif ask.need == "optional":
        ask.ask = True
        ask.blocking = False
        ask.question = (
            f"可以回答，但{names_s}的具体标准各省/市有差异。"
            f"方便的话告诉我**案发地（省或市）**，答案会更准。")
    else:
        ask.ask = False
    return ask


def render(a):
    L = [f"地区判断  {a.need}"
         + ("（因问数额而升级）" if a.by_standard else "")
         + ("  [需追问]" if a.ask else "")
         + ("  [硬阻塞]" if a.blocking else "")
         + f"  来源 {a.source}" + (f" {a.score:.3f}" if a.score else "")]
    if a.topics:
        L.append(f"涉及领域  {'、'.join(a.topics)}")
    L.append(f"理由      {a.reason}")
    if a.hint:
        L.append(f"核查方向  {a.hint}")
    if a.question:
        L.append(f"追问话术  {a.question}")
    return "\n".join(L)


# ---------------------------------------------------------------- 第二层：语义兜底
#
# 规则表的短板是措辞——"楼下跳广场舞太吵""外卖骑手逆行"这类说法一个 cue 都不命中，
# 就会误判成"全国统一"。语义层用检索链上已有的 bge-small-zh 做零样本匹配兜住这层。
#
# 但它**只能升级不能降级**：语义命中一个本身 need=none 的领域（消费者权益那类）
# 不算数，否则"电梯广告收益归谁"会因为语义像"物业管理"而被追问。

_MODEL = None
EMB_MODEL = "BAAI/bge-small-zh-v1.5"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："


def _model(path=EMB_MODEL):
    global _MODEL
    if _MODEL is None:
        import os
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(path, device="cpu")
    return _MODEL


# 领域描述用"用户口吻的典型问法"，不要堆法规名。
# 拿 cues 直接拼是没用的——那等于把关键词匹配再做一遍，学不到任何新东西。
DESC = {
    "heating":   "家里暖气不热、供暖温度不达标、取暖费能不能退、停暖报停怎么办",
    "dog":       "养狗要办证吗、小区能不能养大型犬、遛狗不拴绳被投诉、狗证怎么办",
    "waste":     "垃圾怎么分类、厨余和其他垃圾分不清被罚款、定时定点投放",
    "cityscape": "路边摆摊被城管收了东西、店门口贴广告被查、占道经营怎么处罚",
    "parking":   "停车费一小时多少钱、小区车位只卖不租、路边划的停车位收费",
    "gas":       "燃气开户要多少钱、天然气安检多久一次、瓶装气去哪换",
    "outdoor_ad": "店招牌要多大多高、楼顶广告牌审批、户外广告位怎么申请",
    "greening":  "小区里的树被砍了谁批准、自己院子里能不能砍树、修剪树枝要不要报批",
    "firework":  "过年能不能放鞭炮、哪里禁放烟花、燃放被罚多少钱",
    "fume":      "楼下饭店油烟味太大、烧烤摊排烟熏人、餐饮油烟净化设施",
    "group_rent": "群租房被查房东有责任吗、一个房间打隔断出租、出租房要不要备案",
    "ebike":     "骑电动车不戴头盔被罚多少钱、电动车上牌、楼道充电、超标电动车",
    "housing_fund": "公积金能贷多少、公积金怎么提取、缴存比例是多少",
    "medical_ins": "医保能报销多少、起付线和封顶线、门诊能不能报",
    "min_wage":  "本地最低工资是多少钱一个月、小时工最低工资",
    "maternity": "产假一共能休多少天、生育津贴怎么算、男方陪产假几天",
    "demolition": "拆迁补偿怎么算、安置房面积、征收补偿标准一平米多少钱",
    "urban_mgmt": "违建怎么认定、城管有没有权力拆、私搭乱建被举报",
    "property_fee": "物业费一平米多少钱合理、公摊电费、物业费涨价要不要业主同意",
    "traffic":   "闯红灯扣几分罚多少钱、酒驾怎么处理、交通事故责任怎么划分",
    "safety":    "工地出了事故谁负责、安全生产罚款、特种作业要不要证",
    "fire":      "消防通道被占用、灭火器过期被罚、开业前消防验收",
    "food":      "卖过期食品怎么赔、小作坊无证经营、食品添加剂超标",
    "environment": "工厂排污被举报、噪音扰民、环评要不要做、废气超标罚款",
    "work_injury": "上班路上出车祸算不算工伤、工伤认定流程、十级伤残赔多少钱",
    "personal_injury": "伤残赔偿金怎么算、死亡赔偿金标准、误工费护理费怎么主张",
    "consumer":  "买到假货几倍赔偿、七天无理由退货、主播打赏能不能退",
}


def _desc(t):
    d = DESC.get(t["id"])
    if d:
        return d
    return t["name"] + "。" + "、".join(t["cues"][:8])


def score_topics(query, model=None, topn=3):
    """把 query 和每个领域描述编码，返回 [(相似度, topic), ...] 降序。"""
    m = model or _model()
    descs = [_desc(t) for t in REGION_TOPICS]
    qv = m.encode([QUERY_PREFIX + query], normalize_embeddings=True)[0]
    dv = m.encode(descs, normalize_embeddings=True)
    sims = (dv @ qv).tolist()
    pairs = sorted(((s, t) for s, t in zip(sims, REGION_TOPICS)), key=lambda x: -x[0])
    return pairs[:topn]


def judge_semantic(query, threshold=0.52, margin=0.02, model=None):
    """语义兜底。只有同时满足"够像"和"明显领先第二名"才采纳，否则返回 None。

    门槛定得高是刻意的：语义层的成本是**误追问**，而误追问比漏判更烦人
    ——用户每被多问一次，就多一次觉得系统没看懂他。
    """
    pairs = score_topics(query, model=model)
    if not pairs:
        return None
    best_s, best_t = pairs[0]
    second = pairs[1][0] if len(pairs) > 1 else 0.0
    if best_s < threshold or (best_s - second) < margin:
        return None
    if _ORDER[best_t["need"]] == 0 and _ORDER[best_t["need_std"]] == 0:
        return None            # 命中一个本身全国统一的领域，没有升级意义
    return best_t, best_s, best_s - second


# ---------------------------------------------------------------- 第三层：大模型判断
#
# 规则和语义都是"够用就行"的近似。真正该做这个判断的是大模型——它知道
# "工伤算不算"和"工伤赔多少"的区别、"消费者权益地方条例多但规则统一"这种反直觉事实，
# 规则表只能把这些逐条抄进去。
#
# 所以链路的顺序是 LLM → 规则 → 语义：大模型在就听它的，不在就退回确定性规则，
# 规则措辞没覆盖再让向量兜。三者都在**检索之前**完成。

LLM_PROMPT = """你是法律咨询的分诊员。判断下面这个问题，是否需要用户提供**案发地区**才能给出准确答案。

判断标准只有一个：国家层面有没有给出能直接回答这个问题的实体规则。
- 有 → 不需要地区（民法典、刑法、公司法等全国适用一致）
- 没有，只有地方条例在管 → 需要地区
- 规则全国统一，但具体数额／标准由地方定 → 需要地区（只影响数额）

特别注意：同一个事项，问法不同，结论完全不同。
- 「上班途中被车撞算不算工伤」→ 不需要（《工伤保险条例》第14条全国统一）
- 「工伤十级伤残能赔多少钱」→ 需要（一次性工伤医疗补助金由省级规定）
- 「小区电梯广告收益归谁」→ 不需要（《民法典》第282条）
- 「物业费一平米收多少合理」→ 需要（地方指导价）

也不要被"地方条例数量多"误导：消费者权益的地方条例有几十部，但都是实施性的，
三倍赔偿的规则抄的是《消费者权益保护法》第55条，答案不依赖地方。

问题：{query}

只输出 JSON，不要解释：
{{"need": "required" 或 "optional" 或 "none", "topic": "事项名，不超过6字", "reason": "一句话说明为什么"}}
required = 不给地区就答不了；optional = 能答但标准因地而异；none = 全国统一，不要问。"""


def make_llm(base=None, key=None, model=None, timeout=20):
    """构造一个 OpenAI 兼容的调用函数。没配就返回 None（走规则兜底）。

    环境变量：REGION_LLM_BASE / REGION_LLM_KEY / REGION_LLM_MODEL
    """
    import os
    base = base or os.environ.get("REGION_LLM_BASE")
    key = key or os.environ.get("REGION_LLM_KEY") or ""
    model = model or os.environ.get("REGION_LLM_MODEL") or "gpt-4o-mini"
    if not base:
        return None

    def call(prompt):
        import json as _json
        import urllib.request
        body = _json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
        }).encode("utf-8")
        req = urllib.request.Request(
            base.rstrip("/") + "/chat/completions", data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = _json.loads(r.read().decode("utf-8"))
        return d["choices"][0]["message"]["content"]

    return call


def _parse_llm(raw):
    """容错解析：模型常把 JSON 包在 ```json 里，或前后带半句废话。"""
    import json as _json
    import re as _re
    if not raw:
        return None
    m = _re.search(r"\{.*\}", raw, _re.S)
    if not m:
        return None
    try:
        return _json.loads(m.group())
    except Exception:
        return None


def judge_llm(query, llm=None):
    """让大模型判断。返回 RegionAsk；调用失败返回 None，由上层退回规则。"""
    llm = llm or make_llm()
    if llm is None:
        return None
    try:
        d = _parse_llm(llm(LLM_PROMPT.format(query=query)))
    except Exception:
        return None
    if not d or d.get("need") not in _ORDER:
        return None

    ask = RegionAsk()
    ask.need = d["need"]
    ask.source = "llm"
    ask.topics = [d.get("topic") or "地方性事项"]
    ask.reason = (d.get("reason") or "").strip() or "由大模型判定为地方性事项"
    if ask.need == "required":
        ask.ask = True
        ask.blocking = True
        ask.question = ("这个问题适用地方规定，各省/市不一样。"
                        "请告诉我**案发地（省或市）**，我按当地条例回答。"
                        "如果不方便提供，我只能给出国家层面的原则性规定。")
    elif ask.need == "optional":
        ask.ask = True
        ask.question = (f"可以回答，但{ask.topics[0]}的具体标准各省/市有差异。"
                        f"方便的话告诉我**案发地（省或市）**，答案会更准。")
    return ask


# ---------------------------------------------------------------- 对外入口
def decide(query, norm=None, regions=None, laws=None, llm=None,
           semantic=False, model=None):
    """检索前的地域判断，按 LLM → 规则 → 语义 三层依次尝试。

    这一层必须在任何检索动作之前调用：池子一旦召回，就已经被地方条例污染了
    （实测 30/30 题的池内都有 ≥3 个省份的地方性法规），那时候再判断等于每题都问。

    semantic 默认 **False**。标定结论（`probe_semantic_calib.py`）：语义层分不开
    该问和不该问——P 组（规则漏掉的应追问）最高相似度 0.551，而 N 组里
    「被邻居家的狗咬伤」有 0.568（语义像"养犬管理"，实际是《民法典》第1245条）。
    两组分布完全重叠，任何单阈值都是"救不回该救的，还多问一个"。
    规则表的短板是措辞覆盖，补 cue 更精准；语义留作开关和后续标定基础。
    """
    # 用户已经给了地区或点名了地方法规，任何一层都不用问
    provided = list(regions or [])
    law_text = " ".join(laws or [])
    named_local = any(k in law_text for k in ("省", "市", "自治区", "自治州", "县"))

    a = judge_llm(query, llm=llm) if (llm or make_llm()) else None
    if a is not None:
        a.provided = provided
        if provided or named_local:
            a.ask = False
            a.blocking = False
            if provided:
                a.reason += f"（用户已指明{'、'.join(provided)}，按当地规定检索）"
        return a

    a = judge(query, norm=norm, regions=regions, laws=laws)
    if a.need != "none" or not semantic:
        return a

    cand = judge_semantic(query, model=model)
    if cand is None:
        return a
    t, s, gap = cand
    std_hits = _hit((query or "") + " " + (norm or ""), STANDARD_CUES)
    out = _build(t, std_hits, provided, named_local, source="semantic")
    out.score = s
    out.reason += f"（规则未命中，由向量模型识别，相似度 {s:.3f}，领先 {gap:.3f}）"
    return out


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("用法: python region_need.py \"问题\" [--json] [--rule-only] [--top]")
        sys.exit(1)
    as_json = "--json" in sys.argv
    rule_only = "--rule-only" in sys.argv
    q = " ".join(a for a in sys.argv[1:] if not a.startswith("--"))

    if "--top" in sys.argv:
        for s, t in score_topics(q):
            print(f"{s:.3f}  {t['name']:<10} need={t['need']:<9} need_std={t['need_std']}")
        sys.exit()

    a = judge(q) if rule_only else decide(q)
    if as_json:
        import json
        from dataclasses import asdict
        print(json.dumps(asdict(a), ensure_ascii=False, indent=2))
    else:
        print(q)
        print(render(a))
