"""Capability-backed squads with explicit planning, production and acceptance duties."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from collections.abc import Sequence

from ..roles.matcher import RoleCandidate, match_stage
from ..roles.models import RoleDefinition, RoleState, StageRequirement
from .dispatch_plan import DispatchPlan, share_duty


@dataclass(frozen=True)
class SquadAssignment:
    role: RoleDefinition
    state: RoleState
    assignment: str
    purpose: str = "execute"
    label: str = ""
    execution_mode: str = "scene"
    # A copy of the work for one of several heroes building at once: the names its objects start with
    # (one per copy, such as "椅子_A") and where each copy stands (x, y, z in meters).
    parts: tuple[str, ...] = ()
    spots: tuple[tuple[float, float, float], ...] = ()
    # A second or later seat of the same hero when a fixed crew needs more heroes than are free
    # ("Hertz·2"): 0 for the hero itself. The runtime gives such a seat an identity of its own.
    clone: int = 0


@dataclass(frozen=True)
class CopyPlan:
    """Several heroes each build their own copy of one thing ("三位英雄各做一把椅子")."""

    copies: int
    heroes: int
    noun: str


@dataclass(frozen=True)
class SquadMatchDiagnostic:
    """Explain the size decision without exposing role internals."""

    requested_size: int
    matched_size: int
    reason: str
    unmet: bool = False


_COLLABORATION_HINTS = (
    "一起", "协作", "合作", "讨论", "小队", "团队", "组队", "多人", "各位", "大家", "共同",
    "一緒に", "協力", "共同で", "チームで", "みんなで", "話し合い", "相談",
    "함께", "협업", "협력", "팀으로", "다 같이", "같이", "논의", "토론",
    "with the team", "as a team", "together", "collaborate", "collaboration", "discuss", "squad", "team",
)
# Creation verbs take an arbitrary object. New object names do not need entries
# in the routing table: "make a cup" and "make a rover" have the same intent.
_CREATION = re.compile(
    r"创建|制作|搭建|建造|生成|设计|建模|复刻|还原|重建|雕刻|做(?!得|过|的|了|法)|建(?!议|筑|立|设)"
    r"|作成|制作|製作|生成|設計|デザイン|モデリング|造形|彫刻|再現|複製|組み立て|作って|作る|作り(?!方)"
    r"|만들어|만들|제작|생성|설계|디자인|모델링|조각|재현|복제|구축|그려|렌더링"
    r"|\b(?:create|make|build|model|generate|design|sculpt|assemble|recreate|replicate|animate|rig|render|draw|craft)\b",
    re.IGNORECASE,
)
_GENERIC_CREATION = re.compile(
    r"创建|制作|搭建|建造|生成|设计|雕刻|做(?:出)?|建(?!议|筑|立|设|模)|作成|製作|設計|デザイン|モデリング|造形|彫刻|再現|複製|"
    r"組み立て|作って|作る|"
    r"만들어|만들|제작|생성|설계|디자인|모델링|조각|재현|복제|구축|그려|렌더링|"
    r"\b(?:create|make|build|generate|design|sculpt|assemble|model|draw|craft)\b",
    re.IGNORECASE,
)
# Japanese and Korean commonly put the requested object before the verb. This
# parser keeps that grammar distinct from capability routing, so arbitrary
# object names still reach the generic geometry path.
_SUBJECT_CREATION = re.compile(
    r"^(?:(?:一人で|一人だけで|単独で|혼자(?:서)?|단독으로)\s*)?(?P<target>.+?)"
    r"(?:を|が|は|을|를|이)?\s*(?:作成して(?:ください|ほしい|もらえますか)?|制作して(?:ください|ほしい)?|"
    r"製作して(?:ください|ほしい)?|作って(?:ください|ほしい|くれ|もらえますか)?|作りたい(?:です)?|作る|"
    r"生成して(?:ください|ほしい)?|デザインして(?:ください|ほしい)?|設計して(?:ください|ほしい)?|"
    r"モデリングして(?:ください|ほしい)?|彫刻して(?:ください|ほしい)?|描いて(?:ください|ほしい)?|"
    r"再現して(?:ください|ほしい)?|複製して(?:ください|ほしい)?|"
    r"만들어\s*(?:줘|주세요|주라|줘요|주실래요)?|만들고\s*싶(?:어|어요|습니다)?|만들(?:어)?\s*주세요|"
    r"제작(?:해\s*(?:줘|주세요|주실래요)?|해줘|해주세요|해)|생성(?:해\s*(?:줘|주세요|주실래요)?|해줘|해주세요|해)|"
    r"설계(?:해\s*(?:줘|주세요)?|해주세요|해)|디자인(?:해\s*(?:줘|주세요)?|해주세요|해)|"
    r"모델링(?:해\s*(?:줘|주세요)?|해주세요|해)|조각(?:해\s*(?:줘|주세요)?|해주세요|해)|"
    r"그려\s*(?:줘|주세요|줘요)?|구축(?:해\s*(?:줘|주세요)?|해주세요|해)|"
    r"재현(?:해\s*(?:줘|주세요)?|해주세요|해)|복제(?:해\s*(?:줘|주세요)?|해주세요|해))\s*[.!?。！？]*$",
    re.IGNORECASE,
)
_COLLOQUIAL_CREATION = re.compile(
    r"^(?:(?:请|麻烦|帮我|给我|为我|帮忙|能否|能不能|可以|能|你|我|想|要|需要|先|再|一起|大家)\s*)*"
    r"(?:弄(?!清|懂|明白)|搞(?!笑|清|懂|明白)|整(?!体|理|齐|洁)|画(?!面|风|得|的|了|过))(?:出)?(?P<target>.+)$",
)
_DESIRED_ARTIFACT = re.compile(
    r"^(?:(?:请|麻烦|能否|能不能|可以)(?:你)?\s*)*"
    r"(?:(?:我|我们)?(?:只)?(?:想要|需要|希望(?:能)?有|要)|给我(?:们)?|"
    r"来(?=[一二两三四五六七八九十百\d几个只辆座盏套件片棵张]))(?P<zh>.+)$"
    r"|^(?:please\s+)?(?:i (?:want|need|would like)|i'd like|give me|can i have|could i have|"
    r"i would love(?: to have)?|i'd love(?: to have)?)\s+(?P<en>.+)$",
    re.IGNORECASE,
)
_DESIRED_CJK_ARTIFACT = re.compile(
    r"^(?P<ja>.+?)(?:が)?(?:欲しい|ほしい)(?:です|ですか)?[。.!?！？]*$|"
    r"^(?P<ko>.+?)(?:을|를)?\s*(?:원해요|원합니다|갖고\s*싶어요|가지고\s*싶어요)[。.!?！？]*$",
    re.IGNORECASE,
)
_NON_ARTIFACT_TARGET = re.compile(
    r"^(?:一(?:个|些|点|份|段|下|次)|更多|你的|你们的|点|些|to\s+|an?\s+|some\s+|your\s+)*"
    r"(?:解释|说明|建议|帮助|指导|答案|答复|方法|教程|步骤|思路|流程|安慰|支持|了解|知道|学习|请教|聊(?:天)?|休息|"
    r"作り方|制作方法|作成方法|作成手順|解説|説明|助言|相談|知りたい|学びたい|"
    r"만드는\s*법|제작\s*방법|만드는\s*방법|설명|해설|조언|상담|방법|절차|알고\s*싶|배우고\s*싶|"
    r"explanations?\b|advice\b|help\b|guidance\b|answers?\b|tutorials?\b|instructions?\b|steps?\b|"
    r"support\b|know\b|learn\b|understand\b|talk\b|rest\b)",
    re.IGNORECASE,
)
_ADVICE_NOMINAL = re.compile(
    r"(?:作り方|作成方法|制作方法|作成手順|制作手順|(?:作る|制作する|作成する)方法)"
    r".*(?:教えて|説明|解説|知りたい|手順)|"
    r"(?:만드는\s*법|만드는\s*방법|제작\s*방법|생성\s*방법|제작\s*절차)"
    r".*(?:알려|설명|해설|배우|알고\s*싶)",
    re.IGNORECASE,
)
_QUANTIFIED_ARTIFACT = re.compile(r"^(?:[一二两三四五六七八九十百\d]+|几)(?:个|只|辆|座|盏|套|件|片|棵|张).+")
_NEGATED_REQUEST = re.compile(
    r"^(?:(?:我|我们|你|请|先|暂时|现在)\s*)*(?:不要|不用|不必|别|无需|不需要|不想|不打算)"
    r"|^(?:please\s+)?(?:do not|don't|no need to|i don't want|i don't need|i do not want|i do not need)\b",
    re.IGNORECASE,
)
_NEGATED_CJK_REQUEST = re.compile(
    r"(?:作成|制作|製作|作|生成|設計|デザイン|モデリング|造形|彫刻|描い|再現|複製)"
    r"(?:らないで|らなくて(?:も)?いい|らなくても大丈夫|りたくない|らない|らずに|しないで|しなくて(?:も)?いい|しない|せずに)"
    r"|(?:만들|제작|생성|설계|디자인|모델링|조각|그리|구축|재현|복제)"
    r"(?:지\s*마|지\s*말(?:아|아줘|아주세요)?|지\s*말고|지\s*않아도\s*(?:돼|됩니다|돼요)|"
    r"고\s*싶지\s*않|지\s*않|\s*필요\s*없)",
    re.IGNORECASE,
)
_ANIMAL_TARGET = re.compile(
    r"(?:(?:喵喵|猫咪|小猫|猫|汪汪|狗狗|小狗|狗|小兔|兔子|兔|熊猫|狐狸|小鸟|鸟|小熊|熊|小马|马|小龙|龙)"
    r"|(?:ねこ|ネコ|子猫|仔猫|いぬ|イヌ|うさぎ|ウサギ|兎|パンダ|きつね|キツネ|とり|クマ|うま|竜|龍|ドラゴン)"
    r"|(?:고양이|강아지|토끼|판다|여우|새|곰|말|용))"
    r"(?:儿)?(?:$|在|坐|站|躺|趴|跑|走|跳|睡|(?:的)?(?:角色|模型|玩偶|雕像)$)"
    r"|\b(?:cats?|kittens?|kitties|kitty|dogs?|puppies|puppy|rabbits?|bunnies|bunny|pandas?|foxes|fox|birds?|bears?|horses?|dragons?)"
    r"(?:$|\s+(?:models?|characters?|figurines?|statues?)$|\s+(?:sitting|standing|lying|running|sleeping)\b)",
    re.IGNORECASE,
)
_NON_GEOMETRY_TARGETS = (
    ("lighting", r"材质|纹理|灯光|光照|照明|マテリアル|テクスチャ|ライト|ライティング|조명|라이팅|재질|텍스처|"
                 r"\b(?:materials?|textures?|lights?|lighting)(?:\s+setup)?"),
    ("product-rendering", r"相机|摄像机|镜头|渲染(?:图|结果)?|カメラ|レンズ|レンダリング|카메라|렌즈|렌더링|"
                          r"\b(?:cameras?|shots?|renders?|renderings?)"),
    ("animation", r"动画|动作|アニメーション|動き|애니메이션|동작|\banimations?"),
    ("rigging", r"骨骼|绑定|リグ|リギング|スケルトン|리깅|리그|스켈레톤|\b(?:rigs?|skeletons?)"),
)
_GEOMETRY_DOMAINS = frozenset({"scene-replication", "scene-assembly", "environment-design", "character-art", "hard-surface"})
# What a creation makes when it is a flat picture or a clip, not something built in the scene: a crew never
# splits it into 3D parts, it shares out the pictures (one per hero) instead.
_MEDIA_TARGET = re.compile(
    r"海报|插画|插图|图片|图像|照片|壁纸|头像|表情包|封面|概念图|原画|立绘|贴图|视频|短片|动图|分镜"
    r"|ポスター|イラスト|画像|写真|壁紙|アイコン|動画|포스터|일러스트|이미지|사진|배경화면|영상|동영상"
    r"|\b(?:posters?|illustrations?|images?|pictures?|photos?|wallpapers?|avatars?|icons?|stickers?|covers?"
    r"|concept art|artworks?|videos?|clips?|gifs?|storyboards?)\b",
    re.IGNORECASE,
)
_ADVICE_START = re.compile(
    r"^(?:(?:请|能否|可以|能不能|能|麻烦|帮我)(?:你)?\s*)*"
    r"(?:如何|怎样|怎么|为什么|解释|讲解|告诉我|教我|讨论|分析)"
    r"|^(?:(?:please|can you|could you|would you)\s+)?"
    r"(?:how\b|why\b|what\b|explain\b|tell me\b|teach me\b|discuss\b|analyse\b|analyze\b)"
    r"|^(?:(?:これ|それ|猫|モデル|シーン)(?:の)?\s*)?(?:どうやって|どのように|なぜ|どうして|説明して|解説して|教えて|知りたい|相談したい)"
    r"|^(?:(?:이|그|고양이|모델|장면)(?:에\s*대해)?\s*)?(?:어떻게|왜|설명해|알려줘|가르쳐줘|알고\s*싶|상담하고\s*싶)",
    re.IGNORECASE,
)
_REVIEW_START = re.compile(
    r"^(?:(?:请|帮我|麻烦|先|只|仅|只需|只要)\s*)*(?:检查|验收|审查)"
    r"|^(?:(?:please|only|just|can you|could you)\s+)*(?:check|review|validate|verify|inspect)\b"
    # Japanese and Korean put the reviewed subject before the verb and keep
    # its case particle attached ("このシーンを確認して", "이 장면을 확인해").
    # The optional subject is intentionally bounded by a particle so an
    # ordinary creation sentence cannot be mistaken for a review request.
    r"|^(?!.*(?:作って|作成して|制作して|製作して|生成して|設計して|デザインして|モデリングして))"
    r"(?:.+?(?:を|が|は)\s*)?(?:確認して|チェックして|検査して|レビューして|点検して)"
    r"|^(?!.*(?:만들어|제작해|생성해|설계해|디자인해|모델링해))"
    r"(?:.+?(?:을|를|이|가|은|는)\s*)?(?:확인해|검사해|검토해|체크해)",
    re.IGNORECASE,
)
_SOLO = re.compile(
    r"独自|单独完成|单人|你一个人|一个英雄|一位英雄|只让|仅由|就你(?:来|做|处理)|只有你"
    r"|一人で|一人だけで|単独で|혼자(?:서|서만)?|단독으로|한\s*명(?:이서|만)"
    r"|\b(?:alone|solo|by yourself|on your own|only you|one hero|single hero)\b",
    re.IGNORECASE,
)
_NEGATED_SOLO = re.compile(
    r"(?:不要|不用|别|不必)(?:你)?(?:独自|单独|一个人)|一人ではなく|一人じゃなく|一人にしない|"
    r"혼자\s*(?:말고|하지\s*말고)|단독으로\s*하지\s*말고|\b(?:not alone|not solo|don't work alone)\b",
    re.IGNORECASE,
)
_FOLLOWUP = re.compile(
    r"^(?:再|稍微|改成|改为|把它|将它|让它|这个|那个|它|保留|继续|接着|撤销|重试)"
    r"|^.{1,24}(?:再|更|稍微).{0,16}(?:一点|一些|点|些)"
    r"|^(?:a little|slightly|make (?:it|that|this)|change (?:it|that|this)|"
    r"move (?:it|that|this)|it|this|that|keep|continue|undo|retry|now (?:move|change|adjust))\b"
    r"|^(?:もう少し|少しだけ|修正して|変更して|続けて|そのまま|これを|それを)"
    r"|^(?:조금\s*더|좀\s*더|수정해|변경해|계속해|그거|이거)",
    re.IGNORECASE,
)


# Several heroes each building their own copy: an automatic crew has at most MAX_AT_ONCE heroes and at most
# MAX_COPIES copies; a crew the user sized in the demo menu has up to MAX_CREW heroes (one pointer each), and all
# of them ask the model at once (the model's own limit backs off while the service is busy).
MAX_AT_ONCE = 3
MAX_CREW = 8
MAX_COPIES = 12
# Copies stand in a row along X this far apart (meters).
COPY_SPACING = 1.5
_ZH_DIGITS = {"零": 0, "一": 1, "两": 2, "二": 2, "俩": 2, "三": 3, "仨": 3, "四": 4, "五": 5, "六": 6, "七": 7,
              "八": 8, "九": 9}
_WORD_NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
                 "ten": 10, "eleven": 11, "twelve": 12, "두": 2, "세": 3, "네": 4, "다섯": 5, "여섯": 6, "일곱": 7,
                 "여덟": 8, "아홉": 9, "열": 10, "한": 1, "하나": 1}
_COUNT = r"[一两二俩三仨四五六七八九十\d]{1,3}"
# How many heroes the user asks for: "三位英雄", "3 个人", "three heroes", "3人で", "세 명".
_HERO_COUNT = re.compile(
    r"(?P<zh>" + _COUNT + r")\s*(?:位|个|名)?\s*(?:英雄|伙伴|同伴|队友|agent|人(?![物偶像形体类造工]))"
    r"|\b(?P<en>two|three|four|five|six|\d{1,2})\s+(?:heroes|agents|people|teammates|of you)\b"
    r"|(?P<ko>두|세|네|다섯|여섯|\d{1,2})\s*명",
    re.IGNORECASE,
)
# Each hero makes one: "各做一把", "每人一把", "一人一个", "each build a", "one each", "それぞれ", "각자".
_EACH = re.compile(
    r"每(?:人|位|个人|一位|个英雄|位英雄)|各(?:自|做|建|造|制作|搭|画|弄|整|出|来|负责|一|用|生成)|一人一|分别"
    r"|\beach\s+(?:of\s+you\s+|hero\s+|agent\s+)?(?:make|makes|build|builds|model|models|create|creates|craft"
    r"|crafts|design|designs|do|does|sculpt|sculpts|gets?)\b|\bone each\b|\bapiece\b|\bevery (?:hero|agent)\b"
    r"|それぞれ|ずつ|各自|一人一つ|각자|각각|씩",
    re.IGNORECASE,
)
# A counted thing: "三把椅子", "一把椅子", "three chairs", "a chair".
_ZH_QUANTITY = re.compile(
    r"(?P<n>" + _COUNT + r")\s*(?:个|只|辆|座|盏|套|件|片|棵|张|把|台|架|艘|栋|顶|根|条|朵|块|款|份|间|面|尊)"
    r"(?P<noun>[^\s,，。;；、!！?？:：和与及并给让在把将的每各一放摆等]{1,8})"
)
_EN_QUANTITY = re.compile(
    r"\b(?P<n>a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d{1,2})\s+"
    r"(?P<noun>[a-z][a-z-]{1,24}(?:\s+[a-z][a-z-]{1,24}){0,2})",
    re.IGNORECASE,
)
_EN_STOP = re.compile(r"\s+(?:with|and|for|in|on|at|each|apiece|side|by|from|of|that|which|to|please)\b.*$",
                      re.IGNORECASE)
_EN_NOT_THINGS = frozenset({"heroes", "hero", "agents", "agent", "people", "person", "teammates", "of", "each",
                            "more", "few", "little", "bit", "lot", "time", "times", "minute", "minutes"})
_JA_THING = re.compile(r"(?P<noun>[\u30a0-\u30ff\u4e00-\u9fffA-Za-z]{1,10})を")
# Several different things named in a row ("椅子、桌子和灯", "a chair and a table").
_LIST = re.compile(r"[\u4e00-\u9fff]{1,8}(?:、|和|与|跟|及)[\u4e00-\u9fff]{1,8}|\b[a-z]+s?\s*(?:,|and)\s+(?:a|an)\s+[a-z]+",
                   re.IGNORECASE)
# "Everyone each makes one" without a number: as many heroes as may build at once.
_EVERYONE = re.compile(r"大家|各位|你们|所有人|\b(?:every(?:one|body)|each of you|all of you)\b|みんな|皆さん|모두|다들",
                       re.IGNORECASE)
_KO_THING = re.compile(r"(?P<noun>[가-힣A-Za-z]{1,10})\s*(?:을|를)?\s*(?:하나|한\s*개|한\s*대|\d+\s*개)?\s*씩"
                       r"|(?P<object>[가-힣A-Za-z]{1,10})(?:을|를)\s")


def _number(text: str) -> int:
    """A count written in digits, Chinese numerals (up to 99), or an English or Korean word; 0 when unknown."""
    text = text.strip().casefold()
    if text.isdigit():
        return int(text)
    if text in _WORD_NUMBERS:
        return _WORD_NUMBERS[text]
    if text in {"a", "an"}:
        return 1
    if text and all(char in _ZH_DIGITS or char == "十" for char in text):
        if "十" not in text:
            return _ZH_DIGITS.get(text, 0) if len(text) == 1 else 0
        tens, _sep, ones = text.partition("十")
        return (_ZH_DIGITS.get(tens, 0) if tens else 1) * 10 + (_ZH_DIGITS.get(ones, 0) if ones else 0)
    return 0


def _singular(word: str) -> str:
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if re.search(r"(?:s|x|z|ch|sh)es$", word):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def copy_plan(goal: str) -> CopyPlan | None:
    """Whether the goal asks several heroes to each build their own copy of one thing, and of what.

    "三位英雄各做一把椅子", "做三把椅子，每人一把", "three heroes each build a chair" and "make three chairs,
    one each" do; "做三把椅子" alone and "三位英雄一起做一张桌子" do not.
    """
    text = re.sub(r"^\s*@\S+\s+", "", str(goal or "")).strip()
    folded = text.casefold()
    heroes = 0
    for match in _HERO_COUNT.finditer(folded):
        heroes = max(heroes, _number(match.group("zh") or match.group("en") or match.group("ko") or ""))
    rest = _HERO_COUNT.sub(" ", folded)
    count, noun = 0, ""
    nouns = {match.group("noun") for match in _ZH_QUANTITY.finditer(rest)}
    if len(nouns) > 1 or not nouns and _LIST.search(rest):
        # "分别做一把椅子和一张桌子", "分别做椅子、桌子和灯": different things, not copies of one.
        return None
    for match in _ZH_QUANTITY.finditer(rest):
        amount = _number(match.group("n"))
        if amount >= 2 and amount > count or not noun:
            count, noun = max(count, amount), match.group("noun") if amount >= 2 or not noun else noun
    for match in _EN_QUANTITY.finditer(rest):
        words = _EN_STOP.sub("", match.group("noun")).split()
        if not words or words[0] in _EN_NOT_THINGS:
            continue
        amount = _number(match.group("n"))
        if amount >= 2 and amount > count or not noun:
            count, noun = max(count, amount), _singular(words[-1]) if amount >= 2 or not noun else noun
    if not noun:
        found = _JA_THING.search(rest) or _KO_THING.search(rest)
        if found is not None:
            noun = found.group("noun") or (found.groupdict().get("object") or "")
    each = _EACH.search(rest) is not None
    if each and heroes < 2 and count < 2 and _EVERYONE.search(folded):
        heroes = MAX_AT_ONCE
    if count >= 2 and heroes >= 2 or each and (count >= 2 or heroes >= 2):
        copies = count if count >= 2 else heroes
        if copies > MAX_COPIES:
            return None
        crew = min(heroes, copies) if heroes >= 2 else copies
        return CopyPlan(copies, min(crew, MAX_AT_ONCE), noun.strip()[:24])
    return None


# What a fixed crew builds: the parts of one thing, by kind of object, as (Chinese, English, name slug).
# The first ``core`` parts make the thing whole; the rest are extras a larger crew adds. Slugs are
# CamelCase so no part's name prefix starts another's ("Back" never owns "BackLegs").
_PART_SETS = (
    (re.compile(r"椅|凳|chair|stool|seat", re.IGNORECASE), 4,
     (("椅面", "seat", "Seat"), ("椅背", "back", "Back"), ("前腿", "front legs", "FrontLegs"),
      ("后腿", "back legs", "BackLegs"), ("扶手", "armrests", "Armrests"), ("横撑", "stretchers", "Stretchers"),
      ("坐垫", "cushion", "Cushion"), ("装饰", "trim", "Trim"))),
    (re.compile(r"桌|台|table|desk", re.IGNORECASE), 2,
     (("桌面", "top", "Top"), ("桌腿", "legs", "Legs"), ("横撑", "stretchers", "Stretchers"),
      ("抽屉", "drawer", "Drawer"), ("桌边", "edge trim", "Edge"), ("底座", "base", "Base"),
      ("装饰", "trim", "Trim"), ("摆件", "props", "Props"))),
    (re.compile(r"车|vehicle|car|truck|bike", re.IGNORECASE), 3,
     (("车身", "body", "Body"), ("车轮", "wheels", "Wheels"), ("车窗", "windows", "Windows"),
      ("车灯", "lights", "Lights"), ("车顶", "roof", "Roof"), ("保险杠", "bumpers", "Bumpers"),
      ("内饰", "interior", "Interior"), ("装饰", "trim", "Trim"))),
    (re.compile(r"房|屋|建筑|house|hut|building|cabin", re.IGNORECASE), 4,
     (("墙体", "walls", "Walls"), ("屋顶", "roof", "Roof"), ("门", "door", "Door"), ("窗户", "windows", "Windows"),
      ("地基", "foundation", "Foundation"), ("台阶", "steps", "Steps"), ("烟囱", "chimney", "Chimney"),
      ("装饰", "trim", "Trim"))),
    (re.compile(r"场景|房间|客厅|卧室|scene|room|interior", re.IGNORECASE), 3,
     (("地面", "floor", "Floor"), ("墙面", "walls", "Walls"), ("主家具", "main furniture", "MainFurniture"),
      ("次要家具", "side furniture", "SideFurniture"), ("灯具", "lamps", "Lamps"), ("摆件", "props", "Props"),
      ("植物", "plants", "Plants"), ("装饰", "decor", "Decor"))),
    (re.compile(r"角色|人物|机器人|character|robot|figure", re.IGNORECASE), 4,
     (("头部", "head", "Head"), ("躯干", "torso", "Torso"), ("手臂", "arms", "Arms"), ("腿部", "legs", "Legs"),
      ("手", "hands", "Hands"), ("脚", "feet", "Feet"), ("配件", "accessories", "Accessories"),
      ("装饰", "trim", "Trim"))),
)
_GENERIC_PARTS = (1, (("主体", "main body", "Body"), ("底座", "base", "Base"), ("顶部", "top", "Top"),
                      ("侧面", "sides", "Sides"), ("连接件", "joints", "Joints"), ("细节", "details", "Details"),
                      ("配件", "accessories", "Accessories"), ("装饰", "trim", "Trim")))


@dataclass(frozen=True)
class CrewPart:
    """One hero's share of a fixed crew: what it builds, the names its objects start with, and where.

    ``placed`` says the share stands at its own spot (a copy in a row); the parts of one thing share the spot.
    """

    label: str
    prefixes: tuple[str, ...]
    spots: tuple[tuple[float, float, float], ...]
    placed: bool = False


def _counted(goal: str) -> tuple[int, str]:
    """A counted thing in the goal ("三把椅子", "three chairs"): its count and noun; (0, "") when none."""
    text = _HERO_COUNT.sub(" ", re.sub(r"^\s*@\S+\s+", "", str(goal or "")).strip().casefold())
    if len({match.group("noun") for match in _ZH_QUANTITY.finditer(text)}) > 1:
        return 0, ""
    for match in _ZH_QUANTITY.finditer(text):
        amount = _number(match.group("n"))
        if amount >= 2:
            return amount, match.group("noun")
    for match in _EN_QUANTITY.finditer(text):
        words = _EN_STOP.sub("", match.group("noun")).split()
        amount = _number(match.group("n"))
        if words and words[0] not in _EN_NOT_THINGS and amount >= 2:
            return amount, _singular(words[-1])
    return 0, ""


def _part_set(text: str) -> tuple[int, tuple[tuple[str, str, str], ...]]:
    return next(((core, parts) for pattern, core, parts in _PART_SETS if pattern.search(text)), _GENERIC_PARTS)


def _groups(count: int, items: int) -> list[range]:
    """``items`` split into ``count`` runs as even as possible, the longer runs first."""
    size, extra = divmod(items, count)
    runs, start = [], 0
    for index in range(count):
        length = size + (1 if index < extra else 0)
        runs.append(range(start, start + length))
        start += length
    return runs


def _split(base: str, spot: tuple[float, float, float], heroes: int, parts: tuple[tuple[str, str, str], ...],
           core: int, *, chinese: bool, label: str, placed: bool) -> list[CrewPart]:
    """One thing (named ``base``) shared by ``heroes`` heroes: its core parts split among them, extras added when
    there are more heroes than core parts. A single hero builds the whole thing."""
    if heroes <= 1:
        return [CrewPart(label, (base,), (spot,), placed)]
    used = parts[:max(core, min(heroes, len(parts)))]
    shares = []
    for run in _groups(min(heroes, len(used)), len(used)):
        names = ("、".join(used[index][0] for index in run) if chinese else
                 ", ".join(used[index][1] for index in run).capitalize())
        shares.append(CrewPart(f"{label} · {names}" if placed else names,
                               tuple(f"{base}_{used[index][2]}" for index in run), (spot,) * len(run), placed))
    return shares


def crew_plan(goal: str, heroes: int, *, chinese: bool) -> tuple[CrewPart, ...]:
    """The shares of a crew of exactly ``heroes`` heroes (the demo menu's hero count), one per hero.

    A goal that counts copies ("三把椅子", "三位英雄各做一把椅子") deals the copies in turn, as copy_plan does;
    with more heroes than copies, each copy is split into its parts among its heroes. Any other goal splits
    the one thing into its parts (a chair: seat, back, front legs, back legs …). Every share has its own
    object-name prefixes, so no hero edits another's objects and all of them build at once.
    """
    heroes = max(1, min(MAX_CREW, int(heroes)))
    text = re.sub(r"^\s*@\S+\s+", "", str(goal or "")).strip()
    plan = copy_plan(goal)
    copies, noun = (plan.copies, plan.noun) if plan is not None else _counted(goal)
    if copies > MAX_COPIES:
        copies, noun = 0, ""
    core, parts = _part_set(text)
    if copies >= 2:
        noun = noun or ("物体" if chinese else "object")
        if noun.isascii():
            noun = noun[:1].upper() + noun[1:]
        names = [copy_name(noun, index, chinese=chinese) for index in range(copies)]
        labels = [f"{noun} {chr(ord('A') + index)}" for index in range(copies)]
        spots = [copy_spot(index, copies) for index in range(copies)]
        if copies >= heroes:
            # Copies dealt in turn: six chairs for three heroes gives each two.
            return tuple(CrewPart(("、" if chinese else ", ").join(labels[index] for index in run),
                                  tuple(names[index] for index in run), tuple(spots[index] for index in run), True)
                         for run in (range(seat, copies, heroes) for seat in range(heroes)))
        shares: list[CrewPart] = []
        for index, run in enumerate(_groups(copies, heroes)):
            shares += _split(names[index], spots[index], len(run), parts, core, chinese=chinese,
                             label=labels[index], placed=True)
        return tuple(shares)
    base = _crew_noun(text, chinese=chinese)
    if base.isascii():
        base = base[:1].upper() + base[1:]
    return tuple(_split(base, (0., 0., 0.), heroes, parts, core, chinese=chinese, label=base, placed=False))


def _crew_noun(text: str, *, chinese: bool) -> str:
    """The thing the goal makes, for object names: "椅子", "table"; a generic word when none is found."""
    folded = text.casefold()
    for match in _ZH_QUANTITY.finditer(folded):
        return match.group("noun")
    for match in _EN_QUANTITY.finditer(folded):
        words = _EN_STOP.sub("", match.group("noun")).split()
        if words and words[0] not in _EN_NOT_THINGS:
            return _singular(words[-1])
    target = next((found for clause in _clauses(text) if (found := _artifact_target(clause))), "")
    target = re.sub(r"^(?:一|1)?\s*(?:个|只|把|张|辆|座|盏|套|件|台|架|栋|顶)", "", target).strip()
    target = re.sub(r"^(?:a|an|the|some)\s+", "", target, flags=re.IGNORECASE).strip()
    word = re.sub(r"[\s/\\.:,，。!！?？]+", "_", target)[:12].strip("_")
    return word or ("物体" if chinese else "object")


_GENERATION = re.compile(r"生成|生图|文生|图生|\bai\b|tripo|\bgenerat(?:e|ed|ion)\b|生成して|생성", re.IGNORECASE)


def wants_generation(goal: str) -> bool:
    """The user asks for AI-generated assets ("用 AI 生成", "tripo", "generate"), not for modeling them."""
    return bool(_GENERATION.search(str(goal or ""))) or wants_media(goal)


def wants_media(goal: str) -> bool:
    """The creation makes pictures or clips ("生成1张初音的海报", "draw two wallpapers"), not 3D objects.

    A crew shares such a request out by count, one picture per hero; it is never split into 3D parts."""
    targets = [_artifact_target(clause) or "" for clause in _creation_clauses(str(goal or ""))]
    # Every thing named must be a picture or a clip: "一把椅子和一张海报" still builds a chair in the scene.
    items = [item.strip() for target in targets
             for item in re.split(r"和|与|跟|及|以及|还有|、|,|，|;|；|\band\b|\bplus\b", target, flags=re.IGNORECASE)]
    items = [item for item in items if item]
    return bool(items) and all(_MEDIA_TARGET.search(item) for item in items)


def media_count(goal: str) -> int:
    """How many pictures or clips a media request asks for ("4 张海报", "three posters"); 1 when it names none."""
    text = _HERO_COUNT.sub(" ", re.sub(r"^\s*@\S+\s+", "", str(goal or "")).strip().casefold())
    counts = [_number(match.group("n")) for match in _ZH_QUANTITY.finditer(text)]
    counts += [_number(match.group("n")) for match in _EN_QUANTITY.finditer(text)
               if _MEDIA_TARGET.search(match.group("noun"))]
    return max([count for count in counts if count > 0] or [1])


def copy_name(noun: str, index: int, *, chinese: bool) -> str:
    """The name a copy's objects start with: "椅子_A", "Chair_B"."""
    letter = chr(ord("A") + index)
    base = re.sub(r"[\s/\\.:]+", "_", noun.strip()) or ("物体" if chinese else "Object")
    if base.isascii():
        base = base[:1].upper() + base[1:]
    return f"{base}_{letter}"


def copy_spot(index: int, copies: int) -> tuple[float, float, float]:
    """Where copy ``index`` of ``copies`` stands: a row along X, centred on the origin."""
    return (round((index - (copies - 1) * .5) * COPY_SPACING, 3), 0., 0.)


# Capability hints refine the production assignment; they do not determine
# whether an arbitrary object request is a creation task.
_DOMAINS = (
    ("scene-replication", ("复刻", "还原场景", "重建场景", "recreate", "replicate", "再現", "複製", "재현", "복제"), "Match the supplied reference", "按参考还原场景"),
    ("scene-assembly", ("场景", "小屋", "房屋", "建筑", "低多边形", "搭建", "scene", "house", "hut", "building", "build", "low poly", "シーン", "家", "建物", "建築", "장면", "집", "건물", "건축"), "Build or edit the requested scene", "搭建或调整场景"),
    ("environment-design", ("环境", "地形", "森林", "城市", "terrain", "environment", "landscape", "環境", "地形", "森", "都市", "환경", "지형", "숲", "도시"), "Build the environment", "搭建环境与布局"),
    ("character-art", ("角色", "人物", "生物", "character", "creature", "キャラクター", "人物", "生き物", "캐릭터", "인물", "생물"), "Create or edit the character", "制作或调整角色"),
    ("hard-surface", ("建模", "模型", "机械", "道具", "车辆", "model", "modeling", "prop", "vehicle", "sculpt", "モデル", "モデリング", "機械", "小道具", "車", "모델", "모델링", "기계", "소품", "차량"), "Build or edit the requested geometry", "制作或调整模型结构"),
    ("rigging", ("绑定", "骨骼", "rig", "rigging", "skeleton", "リグ", "リギング", "スケルトン", "리깅", "리그", "스켈레톤"), "Rig the requested asset", "完成绑定与骨骼设置"),
    ("animation", ("动画", "动作", "animate", "animation", "motion", "アニメーション", "動き", "애니메이션", "동작"), "Create or edit the requested animation", "制作或调整动画"),
    ("lighting", ("灯光", "打光", "材质", "纹理", "木质", "木色", "配色", "暖色", "lighting", "light", "material", "texture", "wooden", "warm color", "照明", "ライティング", "ライト", "マテリアル", "テクスチャ", "조명", "라이팅", "재질", "텍스처"), "Adjust the requested materials and lighting", "调整材质与灯光"),
    ("product-rendering", ("渲染", "镜头", "相机", "render", "rendering", "camera", "レンダリング", "カメラ", "レンズ", "렌더링", "카메라", "렌즈"), "Set up and produce the requested render", "设置镜头并完成所需渲染"),
    ("optimization", ("优化", "减面", "性能", "optimize", "optimization", "performance", "最適化", "軽量化", "최적화", "성능"), "Optimize the requested result", "优化结果与性能"),
    ("export", ("导出", "交付", "export", "delivery", "エクスポート", "書き出し", "납품", "내보내기"), "Prepare the requested delivery", "准备所需导出与交付"),
    ("review", ("检查", "验收", "审查", "check", "review", "validate", "verify", "inspect", "確認", "チェック", "検査", "レビュー", "검사", "검토", "확인", "체크"), "Check observable results against the goal", "根据目标检查实际结果"),
)
_DOMAIN_BY_TAG = {domain[0]: domain for domain in _DOMAINS}
_LABELS = {
    "scene-replication": ("Reference recreation", "参考还原"),
    "scene-assembly": ("Scene assembly", "场景搭建"),
    "environment-design": ("Environment", "环境布局"),
    "character-art": ("Character", "角色制作"),
    "hard-surface": ("Structure", "结构制作"),
    "rigging": ("Rigging", "骨骼绑定"),
    "animation": ("Animation", "动画制作"),
    "lighting": ("Materials and lighting", "材质灯光"),
    "product-rendering": ("Rendering", "镜头渲染"),
    "optimization": ("Optimization", "性能优化"),
    "export": ("Delivery", "导出交付"),
    "review": ("Acceptance", "检查验收"),
}


def _mentions(text: str, terms: tuple[str, ...]) -> bool:
    return any((re.search(r"\b" + re.escape(term) + r"\b", text) is not None)
               if term.isascii() else term in text for term in terms)


def _clauses(goal: str) -> tuple[str, ...]:
    text = re.sub(r"^\s*@\S+\s+", "", str(goal or "").casefold()).strip()
    return tuple(part.strip() for part in re.split(
        r"[,，;；。.!！?？\n]|然后|接着|\bthen\b|(?:并且|并|而且)(?=创建|制作|搭建|建造|生成|设计|建模|做)"
        r"|\band\s+(?=(?:create|make|build|model|generate|design|render)\b)", text)
                 if part.strip())


def _desired_target(text: str) -> str | None:
    desired = _DESIRED_ARTIFACT.match(text)
    if desired:
        return (desired.group("zh") or desired.group("en")).strip()
    desired_cjk = _DESIRED_CJK_ARTIFACT.match(text)
    if desired_cjk:
        return (desired_cjk.group("ja") or desired_cjk.group("ko")).strip()
    return None


def _information_target(target: str) -> bool:
    """A requested tutorial is advice, even when its title names creation verbs."""
    head = re.split(r"并|然后|接着|\b(?:and|then)\b", target, maxsplit=1, flags=re.I)[0]
    head = re.sub(r"[\s吗呢吧呀啊啦么嘛?!！？。]+$", "", head).strip()
    return bool(_NON_ARTIFACT_TARGET.match(head) or _ADVICE_NOMINAL.search(head) or re.search(
        r"(?:方法|教程|步骤|思路|流程|\b(?:tutorials?|instructions?|explanations?))$", head, re.I))


def _artifact_target(clause: str) -> str | None:
    """Extract the requested output, excluding a bare capability question."""
    subject_creation = _SUBJECT_CREATION.match(clause)
    desired = _desired_target(clause)
    if subject_creation:
        target = subject_creation.group("target").strip()
    elif desired is not None:
        if _information_target(desired):
            return None
        # Parse the desired object before searching its name for verbs: the
        # "model" in "I want a cat model" is a noun, not a new action.
        target = re.sub(r"^to\s+", "", desired, flags=re.I)
        action = _CREATION.match(target)
        colloquial = _COLLOQUIAL_CREATION.match(target)
        if action is not None:
            target = target[action.end():].strip()
        elif colloquial is not None:
            target = colloquial.group("target").strip()
        elif re.match(r"修改|调整|删除|移动|旋转|缩放|把|将|让|继续|再|"
                      r"(?:edit|adjust|delete|move|rotate|scale|continue)\b", target, re.I):
            return None
    elif (action := _CREATION.search(clause)) is not None:
        prefix = clause[:action.start()]
        if re.search(r"如何|怎样|怎么|为什么|解释|讲解|告诉我|教我|了解|知道|"
                     r"\b(?:how|why|explain|discuss|learn about|tell me)\b", prefix, re.I):
            return None
        target = clause[action.end():].strip()
        if not target and action.group() in {"建模", "model", "rig", "animate", "render"}:
            return action.group()
    elif (colloquial := _COLLOQUIAL_CREATION.match(clause)) is not None:
        target = colloquial.group("target").strip()
    elif _QUANTIFIED_ARTIFACT.match(clause):
        target = clause
    else:
        return None
    target = re.sub(r"[\s吗呢吧呀啊啦么嘛?!！？。]+$", "", target).strip()
    if (not target or re.fullmatch(r"(?:一?(?:个|只|些|点|下)|一下子|it|this|that)", target, re.I)
            or _information_target(target)):
        return None
    return target


def is_followup(goal: str) -> bool:
    """Recognize contextual adjustments, never an explicit fresh creation."""
    text = re.sub(r"^\s*@\S+\s+", "", str(goal or "")).strip()
    text = _desired_target(text) or text
    if re.search(r"新(?:建|的|增)|重新(?:创建|制作|搭建)|另(?:一|做)|\b(?:new|another|from scratch)\b", text, re.I):
        return False
    # Pronoun edits such as "make it taller" are adjustments despite "make".
    return bool(_FOLLOWUP.search(text)) and not bool(re.search(
        r"创建|制作|搭建|建造|生成|复刻|重建|做(?:个|一个)|\b(?:create|build|generate|recreate)\b", text, re.I))


# A message that only asks to go on with the task as it stands: "继续", "接着做", "continue", "続けて", "계속해".
_RESUME = re.compile(
    r"^(?:(?:请|麻烦|那就|那|好|好的|ok|嗯|大家|你们|你)\s*[，,]?\s*)*"
    r"(?:继续|接着|继续做|接着做|继续干|接着干|继续完成|接着完成|继续搞|继续吧|接着来|继续执行|继续任务|继续当前任务"
    r"|go on|continue|keep going|resume|carry on|please continue|continue the task"
    r"|続けて(?:ください)?|続き(?:を)?(?:お願いします)?|계속(?:해)?(?:\s*(?:줘|주세요|해요))?)"
    r"\s*(?:吧|呀|啊|哦|～|~)?\s*[。.!！]*\s*$",
    re.IGNORECASE,
)


def is_resume_request(goal: str) -> bool:
    """The message only asks to go on with the task in hand ("继续", "continue"), nothing new: a crew that was
    building at once picks up its shares again, each hero where it left off."""
    return bool(_RESUME.match(re.sub(r"^\s*@\S+\s+", "", str(goal or "")).strip()))


def is_solo_request(goal: str) -> bool:
    text = _NEGATED_SOLO.sub("", str(goal or ""))
    return bool(_SOLO.search(text))


def _creation_clauses(goal: str) -> tuple[str, ...]:
    result = []
    for clause in _clauses(goal):
        if _ADVICE_START.search(clause) or _REVIEW_START.search(clause):
            continue
        if (_NEGATED_REQUEST.search(_NEGATED_SOLO.sub("", clause))
                or _NEGATED_CJK_REQUEST.search(clause)):
            continue
        if _artifact_target(clause) is not None:
            result.append(clause)
    return tuple(result)


def is_creation_request(goal: str) -> bool:
    """Classify action grammar before capability nouns or review suffixes."""
    return not is_followup(goal) and bool(_creation_clauses(goal))


def _creation_target_kinds(goal: str) -> set[str]:
    """Distinguish a created object from its finish and later render operation.

    We classify the grammatical target of a creation verb, not object names.
    Unknown targets remain geometry; a closed list describes non-geometric
    Blender resources such as materials, animation and cameras.
    """
    kinds: set[str] = set()
    for clause in _creation_clauses(goal):
        action = _GENERIC_CREATION.search(clause)
        prefix = clause[:action.start()] if action else clause
        if re.search(r"建模|复刻|重建|还原(?:场景|模型)|\b(?:recreate|replicate)\b", prefix, re.I):
            kinds.add("geometry")
        if (action is None and _desired_target(clause) is None and _COLLOQUIAL_CREATION.match(clause) is None
                and _QUANTIFIED_ARTIFACT.match(clause) is None):
            continue
        target = _artifact_target(clause) or ""
        head = re.split(r"并|然后|接着|附带|带有|包含|带|\b(?:with|and|then|for|of|on|in)\b", target, maxsplit=1)[0].strip()
        special = next((tag for tag, pattern in _NON_GEOMETRY_TARGETS
                        if re.search(r"(?:" + pattern + r")\s*$", head, re.I)), None)
        kinds.add(special or ("character-art" if _ANIMAL_TARGET.search(head) else "geometry"))
    return kinds


def _advice_intent(goal: str) -> bool:
    return bool(_ADVICE_START.search(goal)) or _information_target(_desired_target(goal) or goal) or _mentions(
        goal, ("如何", "怎样", "怎么", "为什么", "解释", "讲解", "告诉我", "教我", "了解", "知道",
               "どうやって", "どのように", "なぜ", "どうして", "説明", "解説", "教えて", "知りたい", "方法", "手順",
               "어떻게", "왜", "설명", "해설", "알려줘", "가르쳐줘", "알고 싶", "방법", "절차",
               "how", "why", "explain", "tell me", "teach me"),
    )


def wants_team(goal: str) -> bool:
    """The message asks for a team ("组队", "together", ...) and not for one hero."""
    return not is_solo_request(goal) and _mentions(str(goal or "").casefold(), _COLLABORATION_HINTS)


def minimum_squad_size(goal: str, *, target: str = "", team: bool = False) -> int:
    """One hero plans, builds and checks a creation; a team (the chat's team
    toggle or team wording) splits it into planning, production and review."""
    if is_solo_request(goal):
        return 1
    if is_creation_request(goal):
        return 3 if team or wants_team(goal) else 1
    text = str(goal or "").casefold()
    if _advice_intent(text) or _REVIEW_START.search(text):
        return 1
    return 2 if _mentions(text, _COLLABORATION_HINTS) else 1


def _candidate(
    tags: tuple[str, ...], goal: str, available: Sequence[RoleDefinition],
    eligible: Sequence[RoleState], *, excluded: set[str], preferred: str = "",
    has_references: bool = False,
) -> RoleCandidate | None:
    """Try ordered capabilities; never fill an empty seat with an unrelated role."""
    for tag in tags:
        matches = match_stage(
            available, eligible,
            StageRequirement(id=tag, name=tag, goal=goal, required_tags=(tag,),
                             input_types=("reference",) if has_references else (),
                             review_required=tag in {"review", "validation", "scene-validation"}),
            exclude_state_ids=excluded,
        )
        matches.sort(key=lambda item: (
            item.state.id != preferred, tag not in item.role.routing_tags,
            -item.score, item.role.id, item.state.id,
        ))
        if matches:
            return matches[0]
    return None


def _single_builder(
    goal: str, domains: Sequence[tuple], available: Sequence[RoleDefinition],
    eligible: Sequence[RoleState], preferred_state_id: str, *, chinese: bool, has_references: bool,
) -> tuple[SquadAssignment, ...]:
    """One hero for the whole creation: the preferred hero when it is qualified for
    any capability of its production domains, else the best match for the first domain."""
    production = _production(domains)
    preferred = [state for state in eligible if state.id == preferred_state_id]
    chosen = next((selected for _domain, tags in production for tag in tags
                   if (selected := _candidate((tag,), goal, available, preferred, excluded=set(),
                                              has_references=has_references)) is not None), None)
    if chosen is None:
        chosen = next((selected for _domain, tags in production
                       if (selected := _candidate(tags, goal, available, eligible, excluded=set(),
                                                  has_references=has_references)) is not None), None)
    if chosen is None:
        return ()
    duties = "；".join(dict.fromkeys(domain[3] if chinese else domain[2] for domain, _tags in production))
    return (SquadAssignment(chosen.role, chosen.state, duties, "execute",
                            "规划、制作、自检" if chinese else "Plan, build, self-check", "scene"),)


def _production(domains: Sequence[tuple]) -> list[tuple[tuple, tuple[str, ...]]]:
    """The production domains of a creation and the capability tags that can build each."""
    production = [domain for domain in domains if domain[0] != "review"]
    if not production or production[0][0] == "scene-assembly":
        production = [_DOMAIN_BY_TAG["hard-surface"]] + [
            domain for domain in production if domain[0] != "scene-assembly"]
    scene_request = any(domain[0] == "scene-assembly" for domain in domains)
    return [(domain, (domain[0], "scene-assembly") if domain[0] == "hard-surface" and scene_request else (domain[0],))
            for domain in production]


def builder_candidates(
    goal: str, roles: Sequence[RoleDefinition], states: Sequence[RoleState], *, has_references: bool = False,
) -> tuple[RoleCandidate, ...]:
    """Heroes among ``states`` who could build this creation alone, best first (the "Switch hero" list)."""
    available = [role for role in roles if role.enabled]
    enabled = {role.id for role in available}
    eligible = [state for state in states if state.role_id in enabled
                and state.status in {"available", "idle"} and not state.preferences.get("temporary_hero")]
    creation, _advice, _review_only, domains = _goal_shape(goal)
    if not creation:
        return ()
    found: dict[str, RoleCandidate] = {}
    for _domain, tags in _production(domains):
        for tag in tags:
            for match in match_stage(
                    available, eligible,
                    StageRequirement(id=tag, name=tag, goal=goal, required_tags=(tag,),
                                     input_types=("reference",) if has_references else ())):
                found.setdefault(match.state.id, match)
    return tuple(sorted(found.values(), key=lambda item: (-item.score, item.role.id, item.state.id)))


def _domain_assignment(candidate: RoleCandidate, tag: str, *, chinese: bool,
                       advice: bool = False) -> SquadAssignment:
    domain = _DOMAIN_BY_TAG[tag]
    description = domain[3] if chinese else domain[2]
    if advice:
        description = ("回答相关问题：" if chinese else "Explain the requested topic: ") + description
    readonly = advice or tag == "review"
    return SquadAssignment(candidate.role, candidate.state, description,
                           "plan" if advice else "review" if tag == "review" else "produce",
                           _LABELS[tag][int(chinese)], "read_only" if readonly else "scene")


def _append_assignment(result: list[SquadAssignment], assignment: SquadAssignment) -> None:
    duplicate = next((index for index, item in enumerate(result)
                      if item.state.id == assignment.state.id), None)
    if duplicate is None:
        result.append(assignment)
        return
    existing = result[duplicate]
    result[duplicate] = replace(existing, assignment=existing.assignment + "; " + assignment.assignment,
                                label=existing.label + " / " + assignment.label)


def select_squad(
    goal: str, roles: Sequence[RoleDefinition], states: Sequence[RoleState], *,
    preferred_state_id: str = "", target: str = "", chinese: bool = False,
    has_references: bool = False, team: bool = False, crew: int = 0,
) -> tuple[SquadAssignment, ...]:
    """Assign distinct, qualified colleagues and preserve explicitly requested work.

    A creation goal gets one hero who plans, builds and checks it: the preferred
    (current) hero when it can do this kind of work, otherwise the best qualified
    one. ``team`` (or team wording in the goal) asks for planning, production and
    review by different heroes instead. ``crew`` (the demo menu's hero count, 2–8)
    makes a creation exactly that many builders working at once (``crew_plan``).
    """
    available = [role for role in roles if role.enabled]
    if not available:
        return ()
    by_role = {role.id: role for role in available}
    eligible = [state for state in states if state.role_id in by_role
                and state.status in {"available", "idle"} and not state.preferences.get("temporary_hero")]
    addressed = next((state for state in eligible if state.id == target or state.role_id == target), None) if target else None
    if target and addressed is None:
        raise ValueError("The addressed hero is unavailable")
    preferred = next((state for state in eligible if state.id == preferred_state_id), None)
    creation, advice, review_only, domains = _goal_shape(goal)
    solo = is_solo_request(goal)
    team = (team or wants_team(goal)) and not solo
    if addressed is not None and (solo or not creation or not team):
        # The addressed hero handles it alone; a creation reads like any single builder.
        label = (("规划、制作、自检" if chinese else "Plan, build, self-check") if creation else
                 "回答问题" if chinese and advice else "主导" if chinese else "Lead")
        return (SquadAssignment(by_role[addressed.role_id], addressed,
                                "处理这条指令" if chinese else "Handle this request",
                                "plan" if advice else "review" if review_only else "execute",
                                label, "read_only" if advice or review_only else "scene"),)
    result: list[SquadAssignment] = []
    if crew == 1 and creation and addressed is None:
        return _single_builder(goal, domains, available, eligible, preferred_state_id,
                               chinese=chinese, has_references=has_references)
    if crew >= 2 and creation and not solo and addressed is None:
        if wants_media(goal):
            # Pictures are not built from parts: as many heroes as pictures, one picture each.
            pictures = min(crew, media_count(goal))
            if pictures <= 1:
                return _single_builder(goal, domains, available, eligible, preferred_state_id,
                                       chinese=chinese, has_references=has_references)
            squad = _media_crew(goal, pictures, domains, available, eligible, preferred_state_id, team=team,
                                chinese=chinese, has_references=has_references)
        else:
            squad = _fixed_crew(goal, crew, domains, available, eligible, preferred_state_id, team=team,
                                chinese=chinese, has_references=has_references)
        if squad:
            return squad
    copies = copy_plan(goal) if creation and not solo and addressed is None else None
    if copies is not None:
        squad = _copy_squad(goal, copies, domains, available, eligible, preferred_state_id, team=team,
                            chinese=chinese, has_references=has_references)
        if squad:
            return squad
    if creation and not team:
        return _single_builder(goal, domains, available, eligible, preferred_state_id,
                               chinese=chinese, has_references=has_references)
    return _squad(goal, domains, by_role, available, eligible, preferred, addressed, creation=creation,
                  advice=advice, review_only=review_only, solo=solo, target=target, chinese=chinese,
                  has_references=has_references, result=result)


def dispatch_squad(
    goal: str, plan: DispatchPlan, roles: Sequence[RoleDefinition], states: Sequence[RoleState], *,
    preferred_state_id: str = "", team: bool = False, chinese: bool = False, has_references: bool = False,
) -> tuple[SquadAssignment, ...]:
    """Seats for a plan the lead made (``dispatch_plan.py``): one builder per share, all at once, and a reviewer
    with Team on. A share's ``parts`` are what the crew lets it change (its objects' names and its prefix), its
    spot the first of its objects' places when the caller knows them (the stage parks its pointer there).
    Empty for a plan that does not split: the keyword planner (``select_squad``) seats it."""
    if not plan.parallel:
        return ()
    available = [role for role in roles if role.enabled]
    eligible = [state for state in states if state.role_id in {role.id for role in available}
                and state.status in {"available", "idle"} and not state.preferences.get("temporary_hero")]
    _creation, _advice, _review_only, domains = _goal_shape(goal)
    seats = _crew_builders(goal, len(plan.shares), domains, available, eligible, preferred_state_id,
                           has_references=has_references)
    if len(seats) < len(plan.shares):
        return ()
    result: list[SquadAssignment] = []
    for share, (candidate, clone) in zip(plan.shares, seats):
        duty = share_duty(share, plan, chinese=chinese)
        purpose = "plan" if share.phase == 0 else "produce"
        result.append(SquadAssignment(candidate.role, candidate.state, duty, purpose, share.label, "scene",
                                      share.owned or (share.label,), (), clone))
    if team:
        reviewer = _candidate(("review", "validation", "scene-validation", "technical-review"), goal, available,
                              eligible, excluded={item.state.id for item in result})
        if reviewer is not None:
            result.append(_domain_assignment(reviewer, "review", chinese=chinese))
    return tuple(result)


def _copy_squad(
    goal: str, plan: CopyPlan, domains: Sequence[tuple], available: Sequence[RoleDefinition],
    eligible: Sequence[RoleState], preferred_state_id: str, *, team: bool, chinese: bool, has_references: bool,
) -> tuple[SquadAssignment, ...]:
    """Heroes who each build their own copies, at most MAX_AT_ONCE of them, and a reviewer with Team on.

    Builders come from the creation's own capability first, then any hero who models, assembles scenes or
    otherwise produces. The chat's hero builds when it can. Copies are dealt in turn: six chairs for three
    heroes gives each two. Empty when fewer than two heroes can build.
    """
    tiers = [tags for _domain, tags in _production(domains)] + [("modeling",), ("scene-assembly",), ("execution",)]
    chosen: list[RoleCandidate] = []
    preferred = [state for state in eligible if state.id == preferred_state_id]
    lead = next((found for tags in tiers if preferred and (found := _candidate(
        tags, goal, available, preferred, excluded=set(), has_references=has_references)) is not None), None)
    if lead is not None:
        chosen.append(lead)
    while len(chosen) < plan.heroes:
        taken = {item.state.id for item in chosen}
        found = next((match for tags in tiers if (match := _candidate(
            tags, goal, available, eligible, excluded=taken, has_references=has_references)) is not None), None)
        if found is None:
            break
        chosen.append(found)
    if len(chosen) < 2:
        return ()
    noun = plan.noun or ("物体" if chinese else "object")
    if noun.isascii():
        noun = noun[:1].upper() + noun[1:]
    result: list[SquadAssignment] = []
    for number, candidate in enumerate(chosen):
        indexes = tuple(range(number, plan.copies, len(chosen)))
        parts = tuple(copy_name(noun, index, chinese=chinese) for index in indexes)
        spots = tuple(copy_spot(index, plan.copies) for index in indexes)
        names = tuple(f"{noun} {chr(ord('A') + index)}" for index in indexes)
        if chinese:
            duty = "；".join(f"做{name}（物体名以 {part} 开头），放在 x = {spot[0]:g} m"
                            for name, part, spot in zip(names, parts, spots))
        else:
            duty = "; ".join(f"Build {name} (object names start with {part}) at x = {spot[0]:g} m"
                             for name, part, spot in zip(names, parts, spots))
        result.append(SquadAssignment(candidate.role, candidate.state, duty, "produce", "、".join(names) if chinese
                                      else ", ".join(names), "scene", parts, spots))
    if team:
        reviewer = _candidate(("review", "validation", "scene-validation", "technical-review"), goal, available,
                              eligible, excluded={item.state.id for item in result})
        if reviewer is not None:
            result.append(_domain_assignment(reviewer, "review", chinese=chinese))
    return tuple(result)


def _crew_builders(goal: str, count: int, domains: Sequence[tuple], available: Sequence[RoleDefinition],
                   eligible: Sequence[RoleState], preferred_state_id: str, *,
                   has_references: bool) -> list[tuple[RoleCandidate, int]]:
    """``count`` builders for a crew: the qualified free heroes first (the chat's hero leads when it can), then
    second seats of those heroes in turn ("Hertz·2"), each with its seat number (0 for the hero itself)."""
    tiers = [tags for _domain, tags in _production(domains)] + [("modeling",), ("scene-assembly",), ("execution",)]
    chosen: list[RoleCandidate] = []
    preferred = [state for state in eligible if state.id == preferred_state_id]
    lead = next((found for tags in tiers if preferred and (found := _candidate(
        tags, goal, available, preferred, excluded=set(), has_references=has_references)) is not None), None)
    if lead is not None:
        chosen.append(lead)
    while len(chosen) < count:
        taken = {item.state.id for item in chosen}
        found = next((match for tags in tiers if (match := _candidate(
            tags, goal, available, eligible, excluded=taken, has_references=has_references)) is not None), None)
        if found is None:
            break
        chosen.append(found)
    if not chosen:
        return []
    seats = [(candidate, 0) for candidate in chosen]
    index = 0
    while len(seats) < count:
        candidate = chosen[index % len(chosen)]
        seats.append((candidate, 1 + index // len(chosen)))
        index += 1
    return seats


def _fixed_crew(
    goal: str, count: int, domains: Sequence[tuple], available: Sequence[RoleDefinition],
    eligible: Sequence[RoleState], preferred_state_id: str, *, team: bool, chinese: bool, has_references: bool,
) -> tuple[SquadAssignment, ...]:
    """Exactly ``count`` heroes build at once, one share each (``crew_plan``), and a reviewer with Team on.

    When fewer heroes are free than the crew needs, a builder takes a second seat: the runtime gives it an
    identity of its own ("Hertz·2"), so every share still has a pointer of its own.
    """
    shares = crew_plan(goal, max(2, min(MAX_CREW, int(count))), chinese=chinese)
    seats = _crew_builders(goal, len(shares), domains, available, eligible, preferred_state_id,
                           has_references=has_references)
    if not seats:
        return ()
    result: list[SquadAssignment] = []
    for share, (candidate, clone) in zip(shares, seats):
        prefixes = "、".join(share.prefixes) if chinese else ", ".join(share.prefixes)
        where = ""
        if share.placed:
            xs = sorted({spot[0] for spot in share.spots})
            where = (("，放在 x = " if chinese else " at x = ") + " / ".join(f"{x:g}" for x in xs) + " m")
        duty = (f"做「{share.label}」（物体名以 {prefixes} 开头）{where}" if chinese else
                f"Build {share.label} (object names start with {prefixes}){where}")
        shared = sum(1 for item in shares if set(item.spots) & set(share.spots)) > 1
        if not share.placed or shared:
            duty += ("；和队友做的部分拼成一个整体，位置、比例和他们对齐" if chinese else
                     "; it joins your teammates' parts into one whole, so match their placement and scale")
        result.append(SquadAssignment(candidate.role, candidate.state, duty, "produce", share.label, "scene",
                                      share.prefixes, share.spots, clone))
    if team:
        reviewer = _candidate(("review", "validation", "scene-validation", "technical-review"), goal, available,
                              eligible, excluded={item.state.id for item in result})
        if reviewer is not None:
            result.append(_domain_assignment(reviewer, "review", chinese=chinese))
    return tuple(result)


def _media_crew(
    goal: str, count: int, domains: Sequence[tuple], available: Sequence[RoleDefinition],
    eligible: Sequence[RoleState], preferred_state_id: str, *, team: bool, chinese: bool, has_references: bool,
) -> tuple[SquadAssignment, ...]:
    """``count`` heroes each make one of the pictures (or clips) the goal asks for, at the same time.

    Each picture has a name of its own ("海报_A"), so the heroes' results stay apart; nothing is placed in the
    scene by hand, the generation lands where its placeholder is.
    """
    seats = _crew_builders(goal, count, domains, available, eligible, preferred_state_id,
                           has_references=has_references)
    if not seats:
        return ()
    noun = next((match.group("noun") for match in _ZH_QUANTITY.finditer(goal)), "") or _crew_noun(goal, chinese=chinese)
    if noun.isascii():
        noun = noun[:1].upper() + noun[1:]
    result: list[SquadAssignment] = []
    for index, (candidate, clone) in enumerate(seats):
        name = copy_name(noun, index, chinese=chinese)
        label = f"{noun} {chr(ord('A') + index)}"
        duty = (f"做第 {index + 1} 张「{label}」（共 {count} 张，名字用 {name}）；只做这一张，和队友的风格可以不同" if chinese else
                f"Make picture {index + 1} of {count}, {label} (name it {name}); make only this one, your teammates "
                "make the others")
        result.append(SquadAssignment(candidate.role, candidate.state, duty, "produce", label, "scene",
                                      (name,), (copy_spot(index, count),), clone))
    if team:
        reviewer = _candidate(("review", "validation", "scene-validation", "technical-review"), goal, available,
                              eligible, excluded={item.state.id for item in result})
        if reviewer is not None:
            result.append(_domain_assignment(reviewer, "review", chinese=chinese))
    return tuple(result)


def _goal_shape(goal: str) -> tuple[bool, bool, bool, list[tuple]]:
    """Whether the goal creates, asks for advice or only reviews, and its work domains."""
    text = str(goal or "").casefold()
    creation = is_creation_request(goal)
    clauses = _clauses(goal)
    negated = bool(clauses) and all(
        _NEGATED_REQUEST.search(_NEGATED_SOLO.sub("", clause)) or _NEGATED_CJK_REQUEST.search(clause)
        for clause in clauses
    )
    advice = (_advice_intent(text) or negated) and not creation
    review_only = bool(clauses and _REVIEW_START.search(clauses[0])) and not creation
    domains = [domain for domain in _DOMAINS if _mentions(text, domain[1])]
    if advice and not domains and any(_ANIMAL_TARGET.search(clause) for clause in clauses):
        domains.append(_DOMAIN_BY_TAG["character-art"])
    if creation:
        target_kinds = _creation_target_kinds(goal)
        if "character-art" in target_kinds and not any(domain[0] == "character-art" for domain in domains):
            domains.insert(0, _DOMAIN_BY_TAG["character-art"])
        if target_kinds.intersection({"geometry", "character-art"}):
            if not any(domain[0] in _GEOMETRY_DOMAINS for domain in domains):
                domains.insert(0, _DOMAIN_BY_TAG["hard-surface"])
        elif target_kinds:
            # "Create a material for this model" mentions a model as context;
            # it does not ask a second hero to rebuild that model.
            domains = [domain for domain in domains if domain[0] not in _GEOMETRY_DOMAINS]
            for tag, _terms, _english, _localized in _DOMAINS:
                if tag not in target_kinds:
                    continue
                if not any(domain[0] == tag for domain in domains):
                    domains.append(_DOMAIN_BY_TAG[tag])
    if review_only:
        domains = [_DOMAIN_BY_TAG["review"]]
    elif advice and domains:
        domains = domains[-1:]
    if any(domain[0] in {"scene-replication", "environment-design", "character-art", "hard-surface"}
           for domain in domains):
        domains = [domain for domain in domains if domain[0] != "scene-assembly"]
    if domains and domains[0][0] == "scene-replication":
        domains = [domain for domain in domains if domain[0] not in {
            "hard-surface", "character-art", "environment-design", "scene-assembly"}]
    if any(domain[0] == "character-art" for domain in domains):
        domains = [domain for domain in domains if domain[0] != "hard-surface"]
    if creation and not any(domain[0] != "review" for domain in domains):
        domains.insert(0, _DOMAIN_BY_TAG["hard-surface"])
    return creation, advice, review_only, domains


def _squad(
    goal: str, domains: list[tuple], by_role: dict[str, RoleDefinition], available: Sequence[RoleDefinition],
    eligible: Sequence[RoleState], preferred: RoleState | None, addressed: RoleState | None, *,
    creation: bool, advice: bool, review_only: bool, solo: bool, target: str, chinese: bool,
    has_references: bool, result: list[SquadAssignment],
) -> tuple[SquadAssignment, ...]:
    """Planning, production and review by different heroes, or the seats a non-creation goal needs."""
    if creation and not solo:
        # A scene request owns layout and geometry as separate deliverables.
        # Other creation domains keep their specialist producer; a plain noun
        # object request defaults to editable geometry without a noun dictionary.
        production = [domain for domain in domains if domain[0] != "review"]
        if not production or production[0][0] == "scene-assembly":
            production = [_DOMAIN_BY_TAG["hard-surface"]] + [
                domain for domain in production if domain[0] != "scene-assembly"]
        producers: list[SquadAssignment] = []
        scene_request = any(domain[0] == "scene-assembly" for domain in domains)
        for domain in production:
            tags = (domain[0], "scene-assembly") if domain[0] == "hard-surface" and scene_request else (domain[0],)
            selected = _candidate(tags, goal, available, eligible, excluded=set(),
                                  preferred=addressed.id if addressed else "", has_references=has_references)
            if selected:
                # A scene specialist fallback owns assembly, not invented geometry expertise.
                matched_tag = "scene-assembly" if tags == ("hard-surface", "scene-assembly") and not _candidate(
                    ("hard-surface",), goal, [selected.role], [selected.state], excluded=set()) else domain[0]
                _append_assignment(producers, _domain_assignment(selected, matched_tag, chinese=chinese))
        if not producers:
            return ()
        # Reserve actual producers before choosing a planner, so a small roster
        # never spends its only qualified executor on a read-only planning seat.
        target_reviewer = _candidate(("review", "validation", "scene-validation"), goal, available,
                                     [addressed] if addressed else (), excluded=set())
        target_planner = _candidate(("scene-assembly", "scene-planning", "product-planning", "planning"),
                                    goal, available, [addressed] if addressed else (), excluded=set())
        reserved = {item.state.id for item in producers}
        if addressed and target_reviewer and not target_planner:
            reserved.add(addressed.id)
        planner = _candidate(("scene-assembly", "scene-planning", "product-planning", "planning"),
                             goal, available, eligible, excluded=reserved,
                             preferred=addressed.id if addressed and not reserved else "",
                             has_references=has_references)
        if addressed and addressed.id not in reserved:
            # Naming an otherwise unrelated colleague requests their leadership,
            # not permission to invent production capabilities for that hero.
            planner = RoleCandidate(by_role[addressed.role_id], addressed, 1.0, ("addressed lead",))
        if planner:
            result.append(SquadAssignment(
                planner.role, planner.state,
                "规划场景布局、比例与制作分工，给出可执行的结构方案" if chinese else
                "Plan layout, proportions and production responsibilities with an actionable structure brief",
                "plan", "布局规划" if chinese else "Layout plan", "read_only",
            ))
        result.extend(producers)
        reviewer = _candidate(("review", "validation", "scene-validation", "technical-review"),
                              goal, available, eligible, excluded={item.state.id for item in result},
                              preferred=addressed.id if addressed else "")
        if reviewer:
            result.append(_domain_assignment(reviewer, "review", chinese=chinese))
        return tuple(result)
    for tag, _terms, _english, _localized in domains:
        selected = _candidate((tag,), goal, available, eligible, excluded=set(), has_references=has_references)
        if selected:
            _append_assignment(result, _domain_assignment(selected, tag, chinese=chinese, advice=advice))
    if solo and result:
        chosen = next((item for item in result if preferred is not None and item.state.id == preferred.id),
                      result[0])
        return (replace(chosen, assignment="；".join(item.assignment for item in result),
                        label="独自完成" if chinese else "Solo", purpose="execute",
                        execution_mode="read_only" if advice or review_only else "scene"),)
    if not result and preferred is not None:
        result = [SquadAssignment(by_role[preferred.role_id], preferred,
                                  "继续处理这条指令" if chinese else "Continue with this request",
                                  "plan" if advice else "execute", "",
                                  "read_only" if advice else "scene")]
    if not result:
        stage = StageRequirement(id="request", name="request", goal=goal, preferred_tags=("analysis",))
        matches = match_stage(available, eligible, stage)
        if matches:
            result = [SquadAssignment(matches[0].role, matches[0].state,
                                      "理解并处理这条指令" if chinese else "Understand and handle this request",
                                      "plan" if advice else "execute", "", "read_only" if advice else "scene")]
    if result and len(result) < minimum_squad_size(goal, target=target):
        reviewer = _candidate(("review", "validation", "scene-validation"), goal, available, eligible,
                              excluded={item.state.id for item in result})
        if reviewer:
            result.append(_domain_assignment(reviewer, "review", chinese=chinese))
    return tuple(result)


def diagnose_squad(
    goal: str, assignments: Sequence[SquadAssignment], *, target: str = "",
    chinese: bool = False, team: bool = False, crew: int = 0,
) -> SquadMatchDiagnostic:
    requested = minimum_squad_size(goal, target=target, team=team)
    matched = len(assignments)
    builders = sum(1 for assignment in assignments if assignment.parts or assignment.purpose == "produce"
                   and len(assignments) > 1 and assignment.execution_mode == "scene")
    if builders >= 2:
        plan = copy_plan(goal)
        wanted = crew if crew >= 2 else plan.heroes if plan is not None else builders
        reason = (f"{builders} 位英雄同时开工，各做各的" if chinese else
                  f"{builders} heroes build at once, each their own copy")
        if builders < wanted:
            reason += "；能同时开工的英雄不够" if chinese else "; fewer qualified heroes are free"
        return SquadMatchDiagnostic(wanted, matched, reason, builders < wanted)
    if is_solo_request(goal):
        reason = "按你的要求由一位英雄独自完成" if chinese else "One hero will handle your explicit solo request"
    elif is_creation_request(goal) and requested == 1:
        reason = ("创作任务由一位英雄规划、制作并自检；需要分工时打开「组队」" if chinese else
                  "One hero plans, builds and checks a creation; turn on Team to split the work")
    elif requested == 3:
        reason = ("制作任务由布局规划、实际制作和检查验收共同完成" if chinese else
                  "Creation combines planning, production and observable acceptance")
        if target:
            reason += "，指定英雄参与主导" if chinese else "; the addressed hero helps lead"
    elif target:
        reason = "已按点名召集指定英雄" if chinese else "The addressed hero was selected"
    elif requested > 1:
        reason = "按协作意图分配执行与检查" if chinese else "Execution and review reflect your collaboration request"
    elif matched > 1:
        reason = "按任务阶段分配不同专长" if chinese else "Different capabilities were assigned to distinct stages"
    else:
        reason = "单一职责由一位英雄处理" if chinese else "One hero can handle this focused request"
    if matched < requested:
        reason += "；当前可用且符合分工的英雄不足" if chinese else "; fewer qualified heroes are currently available"
    return SquadMatchDiagnostic(requested, matched, reason, matched < requested)


__all__ = [
    "COPY_SPACING", "CopyPlan", "CrewPart", "MAX_AT_ONCE", "MAX_COPIES", "MAX_CREW",
    "SquadAssignment", "SquadMatchDiagnostic", "builder_candidates", "copy_name", "copy_plan", "copy_spot",
    "dispatch_squad",
    "crew_plan", "diagnose_squad", "is_creation_request", "is_followup", "is_resume_request", "is_solo_request",
    "minimum_squad_size",
    "media_count", "select_squad", "wants_generation", "wants_media", "wants_team",
]
