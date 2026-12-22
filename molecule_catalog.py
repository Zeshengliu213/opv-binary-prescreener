# -*- coding: utf-8 -*-
"""Verified Benchmark Donor/Acceptor Catalog, Alias Search Index & Virtual Endgroup Generator."""
from __future__ import annotations

from collections import Counter
import re
from typing import Dict, List, Optional, Tuple

from rdkit import Chem


def norm_token(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


# Chemically verified canonical repeat-unit / monomer SMILES for common OPV Donors
# Format: (Canonical_Name, Aliases_List, Family_Desc_ZH, Verified_SMILES)
PINNED_DONORS: List[Tuple[str, List[str], str, str]] = [
    (
        "PM6",
        ["PBDB-T-2F", "PBDB-TF", "PBDBT-2F"],
        "BDT-BDD 氟代经典通用给体 (~18–20%)",
        "CCCCC(CC)Cc1sc(-c2c3cc(-c4ccc(-c5sc(-c6cccs6)c6c5C(=O)c5c(CC(CC)CCCC)sc(CC(CC)CCCC)c5C6=O)s4)sc3c(-c3cc(F)c(CC(CC)CCCC)s3)c3ccsc23)cc1F",
    ),
    (
        "D18",
        ["PBDT-DTBT"],
        "BDT-DTBT 稠环高电流冠军给体 (~19.5–21%)",
        "CCCCCCC(CCCC)Cc1csc(-c2cc3c4nsnc4c4cc(-c5cc(CC(CCCC)CCCCCC)c(-c6cc7c(-c8cc(F)c(CC(CC)CCCC)s8)c8sccc8c(-c8cc(F)c(CC(CC)CCCC)s8)c7s6)s5)sc4c3s2)c1",
    ),
    (
        "D18-Cl",
        ["D18Cl"],
        "氯代 D18 深 HOMO 高开路电压给体",
        "CCCCCCC(CCCC)Cc1csc(-c2cc3c4nsnc4c4cc(-c5cc(CC(CCCC)CCCCCC)c(-c6cc7c(-c8cc(Cl)c(CC(CC)CCCC)s8)c8sccc8c(-c8cc(Cl)c(CC(CC)CCCC)s8)c7s6)s5)sc4c3s2)c1",
    ),
    (
        "PM7",
        ["PBDB-T-2Cl", "PBDBT-2Cl"],
        "BDT-BDD 氯代深能级给体",
        "CCCCC(CC)Cc1sc(-c2c3ccsc3c(-c3cc(Cl)c(CC(CC)CCCC)s3)c3sc(-c4ccc(-c5sc(-c6cccs6)c6c5C(=O)c5c(CC(CC)CCCC)sc(CC(CC)CCCC)c5C6=O)s4)cc23)cc1Cl",
    ),
    (
        "PTQ10",
        ["PTQ-10"],
        "低成本喹喔啉-噻吩极简高效给体",
        "CCCCCCCCC(CCCCCC)COc1cnc2c(-c3cccs3)c(F)c(F)cc2n1",
    ),
    (
        "PBQx-TF",
        ["PBQxTF"],
        "喹喔啉稠环高填充因子现代给体",
        "CCCCCCC(CCCC)Cc1csc(-c2cc3c4nccnc4c4cc(-c5cc(CC(CCCC)CCCCCC)c(-c6cc7c(-c8cc(F)c(CC(CC)CCCC)s8)c8sccc8c(-c8cc(F)c(CC(CC)CCCC)s8)c7s6)s5)sc4c3s2)c1",
    ),
    (
        "PBQx-TCl",
        ["PBQxTCl"],
        "氯代喹喔啉稠环宽带隙给体",
        "Cc1csc(-c2cc3c4nccnc4c4cc(-c5cc(C)c(-c6cc7c(-c8cc(Cl)c(C)s8)c8sccc8c(-c8cc(Cl)c(C)s8)c7s6)s5)sc4c3s2)c1",
    ),
    (
        "PM1",
        [],
        "BDT-BDD-BT 高性能共聚给体",
        "CCCCCCCCCCc1cc(-c2c3cc(-c4cnc(-c5cc6c(s5)-c5sc(-c7nccc8nsnc78)cc5C6(CC(CC)CCCC)CC(CC)CCCC)c5nsnc45)sc3c(-c3cc(CCCCCCCCCC)c(CCCCCCCCCC)s3)c3ccsc23)sc1CCCCCCCCCC",
    ),
    (
        "PTQ11",
        ["PTQ-11"],
        "甲基化喹喔啉-噻吩给体",
        "CCCCCCCCC(CCCCCC)COc1nc2cc(F)c(F)c(-c3cccs3)c2nc1C",
    ),
    (
        "PBDB-T",
        ["PCE12", "PCE-12"],
        "无卤 BDT-BDD 第一代经典给体",
        "CCCCC(CC)Cc1ccc(-c2c3cc(-c4ccc(-c5scc6c5C(=O)c5c(CC(CC)CCCC)sc(CC(CC)CCCC)c5C6=O)s4)sc3c(-c3ccc(CC(CC)CCCC)s3)c3cc(-c4cccs4)sc23)s1",
    ),
    (
        "PBDB-T-SF",
        ["PCE13"],
        "烷硫基氟代 BDT-BDD 深能级给体",
        "CCCCC(CC)CSc1sc(-c2c3cc(-c4ccc(-c5sc(-c6cccs6)c6c5C(=O)c5c(CC(CC)CCCC)sc(CC(CC)CCCC)c5C6=O)s4)sc3c(-c3cc(F)c(SCC(CC)CCCC)s3)c3ccsc23)cc1F",
    ),
    (
        "PTB7-Th",
        ["PCE10", "PCE-10", "PBDTTT-EFT"],
        "窄带隙 BDT-TT 经典基准给体",
        "CCCCC(CC)COC(=O)c1sc2csc(-c3cc4c(-c5ccc(CC(CC)CCCC)s5)c5sccc5c(-c5ccc(CC(CC)CCCC)s5)c4s3)c2c1F",
    ),
    (
        "L68",
        [],
        "氯代 BDT-苯并三唑宽带隙给体",
        "CCCCCCCCC(CCCCCC)Cn1nc2c(-c3cccs3)c(F)c(F)c(-c3ccc(-c4cc5c(-c6cc(Cl)c(CC(CC)CCCC)s6)c6sccc6c(-c6cc(Cl)c(CC(CC)CCCC)s6)c5s4)s3)c2n1",
    ),
    (
        "PB2",
        [],
        "酯基噻吩宽带隙高结晶给体",
        "CCCCCCCCCCC(CCCCCCCC)COC(=O)c1cc2c(-c3ccc(-c4cc5c(-c6ccc(CC(CC)CCCC)s6)c6sccc6c(-c6ccc(CC(CC)CCCC)s6)c5s4)s3)sc(-c3cccs3)c2s1",
    ),
    (
        "J71",
        [],
        "硅烷基 BDT-苯并三唑宽带隙给体",
        "CCCCCCCCC(CCCCCC)Cn1nc2c(-c3cccs3)c(F)c(F)c(-c3ccc(-c4cc5c(-c6ccc([Si](CCC)(CCC)CCC)s6)c6sccc6c(-c6ccc([Si](CCC)(CCC)CCC)s6)c5s4)s3)c2n1",
    ),
    (
        "J52",
        [],
        "烷基 BDT-苯并三唑宽带隙给体",
        "CCCCCCCCC(CCCCCC)Cn1nc2c(-c3cccs3)c(F)c(F)c(-c3ccc(-c4cc5c(-c6ccc(CC(CC)CCCC)s6)c6sccc6c(-c6ccc(CC(CC)CCCC)s6)c5s4)s3)c2n1",
    ),
    (
        "J61",
        [],
        "烷硫基 BDT-苯并三唑给体",
        "CCCCCCCCCCCSc1ccc(-c2c3cc(-c4ccc(-c5c(F)c(F)c(-c6cccs6)c6nn(CC(CCCCCC)CCCCCCCCC)nc56)s4)sc3c(-c3ccc(SCCCCCCCCCCC)s3)c3ccsc23)s1",
    ),
    (
        "FTAZ",
        ["PBnDT-FTAZ"],
        "氟代苯并三唑经典宽带隙给体",
        "CCCCCCC(CCCC)CCc1c2cc(-c3ccc(-c4c(F)c(F)c(-c5cccs5)c5nn(CC(CCCC)CCCCCC)nc45)s3)sc2c(CCC(CCCC)CCCCCC)c2ccsc12",
    ),
    (
        "PFBZ",
        [],
        "双氟 BDT-苯并三唑宽带隙给体",
        "CCCCCCCCC(CCCCCC)Cn1nc2c(-c3cccs3)c(F)c(F)c(-c3ccc(-c4cc5c(-c6cc(F)c(CC(CC)CCCC)s6)c6sccc6c(-c6cc(F)c(CC(CC)CCCC)s6)c5s4)s3)c2n1",
    ),
    (
        "P2F-EHp",
        [],
        "酰亚胺-苯并三唑深 HOMO 给体",
        "CCCCCCCCN1C(=O)c2c(c(-c3ccc(-c4cc5c(-c6cc(F)c(CC(CC)CCCC)c(F)c6)c6sccc6c(-c6cc(F)c(CC(CC)CCCC)c(F)c6)c5s4)s3)c3nn(CC(CC)CCCC)nc3c2-c2cccs2)C1=O",
    ),
    (
        "PBT1-C",
        ["PBT1-C-MW"],
        "苯基取代 BDT-BDD 高结晶给体",
        "CCCCCCC(CCCC)Cc1ccc(-c2c3cc(-c4ccc(-c5sc(-c6cccs6)c6c5C(=O)c5c(CC(CC)CCCC)sc(CC(CC)CCCC)c5C6=O)s4)sc3c(-c3ccc(CC(CCCC)CCCCCC)cc3)c3ccsc23)cc1",
    ),
    (
        "PTB7",
        [],
        "经典一代 BDT-TT 聚合物给体",
        "CCCCC(CC)COC(=O)c1sc2csc(-c3cc4c(C(CC)CCCC)c5sccc5c(C(CC)CCCC)c4s3)c2c1F",
    ),
    (
        "P3HT",
        ["Poly(3-hexylthiophene)"],
        "聚(3-己基噻吩) 经典低成本基准给体",
        "CCCCCCc1ccsc1",
    ),
    (
        "BTR-Cl",
        ["BTRCl"],
        "全小分子电池 (ASM-OPV) 氯代经典小分子给体",
        "CCCCCCc1cc(-c2cc3c(-c4cc(Cl)c(CC(CC)CCCC)s4)c4sc(-c5cc(CCCCCC)c(-c6cc(CCCCCC)c(-c7ccc(/C=C8/SC(=S)N(CCCCCC)C8=O)s7)s6)s5)cc4c(-c4cc(Cl)c(CC(CC)CCCC)s4)c3s2)sc1-c1cc(CCCCCC)c(-c2ccc(/C=C3\\SC(=S)N(CC(CC)CCCC)C3=O)s2)s1",
    ),
    (
        "DRCN5T",
        [],
        "五联噻吩经典晶态小分子给体",
        "CCCCCCCCc1cc(/C=c2\\sc(=C(C#N)C#N)n(CC)c2=O)sc1-c1cc(CCCCCCCC)c(-c2ccc(-c3sc(-c4sc(/C=c5\\sc(=C(C#N)C#N)n(CC)c5=O)cc4CCCCCCCC)cc3CCCCCCCC)s2)s1",
    ),
]


PINNED_ACCEPTORS: List[Tuple[str, List[str], str, str]] = [
    (
        "L8-BO",
        ["L8BO"],
        "β-支链 Y 系列高 FF 冠军受体 (~19.5–21%)",
        "CCCCCCC(CCCC)Cc1c(/C=C2\\C(=O)c3cc(F)c(F)cc3C2=C(C#N)C#N)sc2c1sc1c3c4nsnc4c4c5sc6c(CC(CCCC)CCCCCC)c(/C=C7\\C(=O)c8cc(F)c(F)cc8C7=C(C#N)C#N)sc6c5n(CC(CC)CCCC)c4c3n(CC(CC)CCCC)c21",
    ),
    (
        "Y6",
        ["BTP-4F", "BTP4F"],
        "A-DA'D-A 里程碑基准稠环受体 (~16–19%)",
        "CCCCCCCCCCCc1c(/C=C2\\C(=O)c3cc(F)c(F)cc3C2=C(C#N)C#N)sc2c1sc1c3c4nsnc4c4c5sc6c(CCCCCCCCCCC)c(/C=C7\\C(=O)c8cc(F)c(F)cc8C7=C(C#N)C#N)sc6c5n(CC(CC)CCCC)c4c3n(CC(CC)CCCC)c21",
    ),
    (
        "BTP-eC9",
        ["eC9", "BTPeC9"],
        "氯代端基 + C9 侧链高电流冠军受体 (~18.5–20.5%)",
        "CCCCCCCCCc1c(/C=C2\\C(=O)c3cc(Cl)c(Cl)cc3C2=C(C#N)C#N)sc2c1sc1c3c4nsnc4c4c5sc6c(CCCCCCCCC)c(/C=C7\\C(=O)c8cc(Cl)c(Cl)cc8C7=C(C#N)C#N)sc6c5n(CC(CCCC)CCCCCC)c4c3n(CC(CCCC)CCCCCC)c21",
    ),
    (
        "Y6-BO",
        ["BTP-4F-12", "Y6BO"],
        "2-丁基辛基吡咯链高溶解度 Y6 衍生物",
        "CCCCCCCCCCCc1c(/C=C2\\C(=O)c3cc(F)c(F)cc3C2=C(C#N)C#N)sc2c1sc1c3c4nsnc4c4c5sc6c(CCCCCCCCCCC)c(/C=C7\\C(=O)c8cc(F)c(F)cc8C7=C(C#N)C#N)sc6c5n(CC(CCCC)CCCCCC)c4c3n(CC(CCCC)CCCCCC)c21",
    ),
    (
        "BO-4Cl",
        ["BTP-4Cl-12"],
        "四氯端基 + 2-BO 侧链窄带隙受体",
        "CCCCCCCCCCCc1c(/C=C2\\C(=O)c3cc(Cl)c(Cl)cc3C2=C(C#N)C#N)sc2c1sc1c3c4nsnc4c4c5sc6c(CCCCCCCCCCC)c(/C=C7\\C(=O)c8cc(Cl)c(Cl)cc8C7=C(C#N)C#N)sc6c5n(CC(CCCC)CCCCCC)c4c3n(CC(CCCC)CCCCCC)c21",
    ),
    (
        "eC9-2Cl",
        [],
        "二氯端基高开路电压 BTP-eC9 衍生物",
        "CCCCCCCCCc1c(/C=C2\\C(=O)c3ccc(Cl)cc3C2=C(C#N)C#N)sc2c1sc1c3c4nsnc4c4c5sc6c(CCCCCCCCC)c(/C=C7\\C(=O)c8ccc(Cl)cc8C7=C(C#N)C#N)sc6c5n(CC(CCCC)CCCCCC)c4c3n(CC(CCCC)CCCCCC)c21",
    ),
    (
        "CH1007",
        [],
        "硒吩稠环超窄带隙近红外高电流受体",
        "CCCCCCCCCCCc1c(/C=C2\\C(=O)c3cc(F)c(F)cc3C2=C(C#N)C#N)[se]c2c1sc1c3c4nsnc4c4c5sc6c(CCCCCCCCCCC)c(/C=C7\\C(=O)c8cc(F)c(F)cc8C7=C(C#N)C#N)[se]c6c5n(CC(CCCC)CCCCCC)c4c3n(CC(CCCC)CCCCCC)c12",
    ),
    (
        "L8-BO-X",
        [],
        "端基甲基化高开路电压 L8-BO 衍生物",
        "CCCCCCC(CCCC)CCc1c(C=C(C)C(=C(C#N)C#N)c2cc(F)c(F)cc2C=O)sc2c1sc1c3c4nsnc4c4c5sc6c(CCC(CCCC)CCCCCC)c(C=C7C(=O)c8cc(F)c(F)cc8C7=C(C#N)C#N)sc6c5n(CC(CC)CCCC)c4c3n(CC(CC)CCCC)c21",
    ),
    (
        "IT-4F",
        ["ITIC-4F", "ITIC-2F"],
        "氟代吲达省并二噻吩经典 A-D-A 受体 (~13–14.5%)",
        "CCCCCCc1ccc(C2(c3ccc(CCCCCC)cc3)c3cc4c(cc3-c3sc5cc(/C=C6\\C(=O)c7cc(F)c(F)cc7C6=C(C#N)C#N)sc5c32)C(c2ccc(CCCCCC)cc2)(c2ccc(CCCCCC)cc2)c2c-4sc3cc(/C=C4\\C(=O)c5cc(F)c(F)cc5C4=C(C#N)C#N)sc23)cc1",
    ),
    (
        "ITIC",
        [],
        "第一代里程碑无卤 A-D-A 非富勒烯受体 (~11–12%)",
        "CCCCCCc1ccc(C2(c3ccc(CCCCCC)cc3)c3cc4c(cc3-c3sc5cc(/C=C6/C(=O)c7ccccc7C6=C(C#N)C#N)sc5c32)C(c2ccc(CCCCCC)cc2)(c2ccc(CCCCCC)cc2)c2c-4sc3cc(/C=C4/C(=O)c5ccccc5C4=C(C#N)C#N)sc23)cc1",
    ),
    (
        "IT-4Cl",
        ["ITIC-4Cl"],
        "四氯端基红移吸收 ITIC 衍生物",
        "CCCCCCc1ccc(C2(c3ccc(CCCCCC)cc3)c3cc4c(cc3-c3sc5cc(/C=C6\\C(=O)c7cc(Cl)c(Cl)cc7C6=C(C#N)C#N)sc5c32)C(c2ccc(CCCCCC)cc2)(c2ccc(CCCCCC)cc2)c2c-4sc3cc(/C=C4\\C(=O)c5cc(Cl)c(Cl)cc5C4=C(C#N)C#N)sc23)cc1",
    ),
    (
        "IT-M",
        ["ITIC-M"],
        "甲基端基高开路电压 ITIC 衍生物",
        "CCCCCCc1ccc(C2(c3ccc(CCCCCC)cc3)c3cc4c(cc3-c3sc5cc(/C=C6/C(=O)c7cc(C)ccc7C6=C(C#N)C#N)sc5c32)C(c2ccc(CCCCCC)cc2)(c2ccc(CCCCCC)cc2)c2c-4sc3cc(/C=C4/C(=O)c5cc(C)ccc5C4=C(C#N)C#N)sc23)cc1",
    ),
    (
        "IDIC",
        [],
        "脂肪链取代平面稠环高迁移率 A-D-A 受体",
        "CCCCCCC1(CCCCCC)c2cc3c(cc2-c2sc(/C=C4\\C(=O)c5ccccc5C4=C(C#N)C#N)cc21)C(CCCCCC)(CCCCCC)c1cc(/C=C2\\C(=O)c4ccccc4C2=C(C#N)C#N)sc1-3",
    ),
    (
        "IEICO-4F",
        [],
        "烷氧基噻吩桥超窄带隙半透明光伏受体",
        "CCCCCCc1ccc(C2(c3ccc(CCCCCC)cc3)c3cc4c(cc3-c3sc(-c5sc(/C=C6\\C(=O)c7cc(F)c(F)cc7C6=C(C#N)C#N)cc5OCC(CC)CCCC)cc32)C(c2ccc(CCCCCC)cc2)(c2ccc(CCCCCC)cc2)c2cc(-c3scc(/C=C5/C(=O)c6cc(F)c(F)cc6C5=C(C#N)C#N)c3OCC(CC)CCCC)sc2-4)cc1",
    ),
    (
        "O-IDTBR",
        ["IDTBR"],
        "绕丹宁端基宽带隙配对 P3HT 经典受体",
        "CCCCCCCCC1(CCCCCCCC)c2cc3c(cc2-c2sc(-c4ccc(/C=C5\\SC(=S)N(CC)C5=O)c5nsnc45)cc21)C(CCCCCCCC)(CCCCCCCC)c1cc(-c2ccc(/C=C4\\SC(=S)N(CC)C4=O)c4nsnc24)sc1-3",
    ),
    (
        "PY-IT",
        ["PYIT"],
        "全聚合物电池 (All-PSC) Y 系列聚合受体基准",
        "CCCCCCCCCCCc1c(/C=C2\\C(=O)c3ccccc3C2=C(C#N)C#N)sc2c1sc1c3c4nsnc4c4c5sc6c(CCCCCCCCCCC)c(/C=C7\\C(=O)c8cc(-c9cccs9)ccc8C7=C(C#N)C#N)sc6c5n(CC(CCCCCCCC)CCCCCCCCCC)c4c3n(CC(CCCCCCCC)CCCCCCCCCC)c21",
    ),
    (
        "N2200",
        ["P(NDI2OD-T2)"],
        "萘酰亚胺经典聚合物受体",
        "CCCCCCCCCCC(CCCCCCCC)CN1C(=O)c2ccc3c4c(c(-c5ccc(-c6cccs6)s5)cc(c24)C1=O)C(=O)N(C(CCCCCCCC)CCCCCCCCCC)C3=O",
    ),
    (
        "PC71BM",
        ["PC70BM", "[70]PCBM"],
        "C70 富勒烯经典基准受体",
        "COC(=O)CCCC1(c2ccccc2)C23c4c5ccc6c7cc8c9c%10c(cc%11cc%12c%13c%14c(cc%15c%16ccc-5c2c%16c2c5c%16c%17c(c(c46)c7c9c%17c4c%10c%11c%13c4c%16c%14c%152)C513)C%12)C8",
    ),
    (
        "PC61BM",
        ["PCBM", "PC60BM", "[60]PCBM"],
        "C60 富勒烯经典基准受体",
        "COC(=O)CCCC1(c2ccccc2)C23c4c5c6c7c8c9c(c%10c%11c2c2c%12c4c4c%13c5c5c7c7c8c8c%14c9c%10c9c%10c%11c2c2c%11c%12c4c4c%12c%13c5c5c7c7c8c8c%14c9c9c%10c2c2c%11c4c4c%12c5c7c5c8c9c2c45)C613",
    ),
]

# Top donors used for fast complementary partner leaderboard screening
LEADERBOARD_DONORS: List[str] = [
    "D18", "PM6", "D18-Cl", "PBQx-TF", "PTQ10", "PM7", "PM1", "L68",
    "PB2", "PTQ11", "PBDB-T-SF", "PBDB-T", "J71", "FTAZ", "PTB7-Th", "P3HT",
]

LEADERBOARD_ACCEPTORS: List[str] = [
    "L8-BO", "BTP-eC9", "Y6", "Y6-BO", "BO-4Cl", "CH1007", "eC9-2Cl",
    "L8-BO-X", "PY-IT", "IT-4F", "IT-4Cl", "ITIC", "IEICO-4F", "O-IDTBR", "PC71BM",
]

AUTO_DONOR_OPTION = "🤖 自动匹配最佳互补给体 (Auto-Screen Top 16 Benchmark Donors)"
CUSTOM_DONOR_OPTION = "✍️ 手动输入 SMILES 或粘贴给体截图 (Custom SMILES / Image)"


def build_molecule_catalog(
    u_d_names: List[str],
    u_d_smis: List[str],
    d_idx_arr,
    u_a_names: List[str],
    u_a_smis: List[str],
    a_idx_arr,
) -> Dict:
    """Build deduplicated, alias-aware searchable catalogs for 930+ Donors and 1,500+ Acceptors."""
    d_counts = Counter(int(x) for x in d_idx_arr)
    a_counts = Counter(int(x) for x in a_idx_arr)

    donor_entries: List[Dict] = []
    seen_d_norm = set()
    d_alias_to_smi: Dict[str, Tuple[str, str]] = {}

    for name, aliases, desc, smi in PINNED_DONORS:
        label = (
            f"⭐ {name}  ({', '.join(aliases[:2])} · {desc})"
            if aliases
            else f"⭐ {name}  ({desc})"
        )
        entry = {
            "name": name,
            "aliases": aliases,
            "desc": desc,
            "smiles": smi,
            "label": label,
            "pinned": True,
        }
        donor_entries.append(entry)
        seen_d_norm.add(norm_token(name))
        d_alias_to_smi[norm_token(name)] = (name, smi)
        for al in aliases:
            seen_d_norm.add(norm_token(al))
            d_alias_to_smi[norm_token(al)] = (name, smi)

    # Sort remaining library donors by frequency in experimental dataset
    lib_d_order = sorted(range(len(u_d_names)), key=lambda i: (-d_counts[i], str(u_d_names[i])))
    for i in lib_d_order:
        nm = str(u_d_names[i]).strip()
        smi = str(u_d_smis[i]).strip()
        nt = norm_token(nm)
        if not nm or not smi or nt in seen_d_norm or nt in ("bddt", "nan", "none"):
            continue
        cnt = d_counts[i]
        label = f"📚 {nm}  (文献库给体 · {cnt} 组实验器件)"
        donor_entries.append({
            "name": nm,
            "aliases": [],
            "desc": f"文献库给体 ({cnt} 组器件)",
            "smiles": smi,
            "label": label,
            "pinned": False,
        })
        seen_d_norm.add(nt)
        d_alias_to_smi[nt] = (nm, smi)

    # Same for Acceptors
    acc_entries: List[Dict] = []
    seen_a_norm = set()
    a_alias_to_smi: Dict[str, Tuple[str, str]] = {}

    for name, aliases, desc, smi in PINNED_ACCEPTORS:
        label = (
            f"⭐ {name}  ({', '.join(aliases[:2])} · {desc})"
            if aliases
            else f"⭐ {name}  ({desc})"
        )
        acc_entries.append({
            "name": name,
            "aliases": aliases,
            "desc": desc,
            "smiles": smi,
            "label": label,
            "pinned": True,
        })
        seen_a_norm.add(norm_token(name))
        a_alias_to_smi[norm_token(name)] = (name, smi)
        for al in aliases:
            seen_a_norm.add(norm_token(al))
            a_alias_to_smi[norm_token(al)] = (name, smi)

    lib_a_order = sorted(range(len(u_a_names)), key=lambda i: (-a_counts[i], str(u_a_names[i])))
    for i in lib_a_order:
        nm = str(u_a_names[i]).strip()
        smi = str(u_a_smis[i]).strip()
        nt = norm_token(nm)
        if not nm or not smi or nt in seen_a_norm or nt in ("nan", "none"):
            continue
        cnt = a_counts[i]
        label = f"📚 {nm}  (文献库受体 · {cnt} 组实验器件)"
        acc_entries.append({
            "name": nm,
            "aliases": [],
            "desc": f"文献库受体 ({cnt} 组器件)",
            "smiles": smi,
            "label": label,
            "pinned": False,
        })
        seen_a_norm.add(nt)
        a_alias_to_smi[nt] = (nm, smi)

    return {
        "donors": donor_entries,
        "acceptors": acc_entries,
        "donor_label_map": {e["label"]: e for e in donor_entries},
        "acc_label_map": {e["label"]: e for e in acc_entries},
        "donor_alias_map": d_alias_to_smi,
        "acc_alias_map": a_alias_to_smi,
    }


def resolve_name_or_smiles(raw_text: str, role: str, catalog: Dict) -> Tuple[Optional[str], Optional[str]]:
    """Resolve either a molecule common name/alias (e.g. 'PM6', 'PBDB-T-2F', 'L8-BO') or raw SMILES."""
    txt = str(raw_text or "").strip()
    if not txt:
        return None, None
    alias_map = catalog["donor_alias_map"] if role == "donor" else catalog["acc_alias_map"]
    nt = norm_token(txt)
    if nt in alias_map:
        nm, smi = alias_map[nt]
        return nm, smi
    # Try RDKit SMILES parse
    mol = Chem.MolFromSmiles(txt)
    if mol is not None and mol.GetNumHeavyAtoms() >= 4:
        return None, Chem.MolToSmiles(mol, canonical=True)
    # Fuzzy substring search in alias map
    if len(nt) >= 2:
        for k, (nm, smi) in alias_map.items():
            if k.startswith(nt) or nt in k:
                return nm, smi
    return None, None


# Substructure SMARTS for 1,1-dicyanomethylene-3-indanone (IC) terminal endgroups
_PATT_IC_RING = Chem.MolFromSmarts("[c:1]1[c:2][c:3][c:4][c:5]2[c:6]1C(=O)C(=C(C#N)C#N)C2")
# Also match isomer where C=O and C=C(CN)2 sit at 1,3 positions of indanone (`C1(=O)c2ccccc2C(=C(C#N)C#N)C1=...`)
_PATT_IC_13 = Chem.MolFromSmarts("[c:1]1[c:2][c:3][c:4][c:5]2[c:6]1C(=O)[#6]C2=C(C#N)C#N")


def generate_virtual_endgroup_analogs(a_mol: Chem.Mol) -> List[Dict[str, str]]:
    """Virtually engineer terminal IC halogenation/methylation analogs (-0H, -2F, -4F, -4Cl, -Me)
    on any recognized A-D-A / A-DA'D-A NFA with indanone-dicyanovinyl endgroups!
    """
    if a_mol is None:
        return []
    matches = a_mol.GetSubstructMatches(_PATT_IC_13) if _PATT_IC_13 else ()
    if not matches and _PATT_IC_RING:
        matches = a_mol.GetSubstructMatches(_PATT_IC_RING)
    if not matches:
        return []

    # Collect outer 4 benzene ring carbons (indices 0,1,2,3 in pattern: ortho1, meta1, meta2, ortho2)
    # In IC-2F / IC-2Cl / IC-M, substituents sit on meta1 (pos 1) and/or meta2 (pos 2)
    ic_rings: List[Tuple[int, int, int, int]] = []
    seen_sets = set()
    for mt in matches:
        key = frozenset(mt[:6])
        if key in seen_sets:
            continue
        seen_sets.add(key)
        ic_rings.append((mt[0], mt[1], mt[2], mt[3]))

    if not ic_rings:
        return []

    def _strip_and_substitute(mode: str) -> Optional[str]:
        rw = Chem.RWMol(Chem.Mol(a_mol))
        # Identify removable single-atom / methyl / methoxy / halogen substituents on the 4 outer IC phenyl carbons
        to_remove = set()
        ring_atom_all = {idx for r in ic_rings for idx in r}
        for r in ic_rings:
            for c_idx in r:
                at = rw.GetAtomWithIdx(c_idx)
                for nb in at.GetNeighbors():
                    nb_i = nb.GetIdx()
                    if nb.IsInRing() or nb_i in ring_atom_all:
                        continue
                    # Remove terminal halogens (-F, -Cl, -Br) or simple methyl (-CH3) on IC phenyl
                    if nb.GetAtomicNum() in (9, 17, 35) and nb.GetDegree() == 1:
                        to_remove.add(nb_i)
                    elif nb.GetAtomicNum() == 6 and nb.GetDegree() == 1:
                        to_remove.add(nb_i)

        # Sort descending so indices of remaining core atoms stay predictable via atom map tags
        for i in range(rw.GetNumAtoms()):
            rw.GetAtomWithIdx(i).SetAtomMapNum(i + 1)
        for rem_idx in sorted(to_remove, reverse=True):
            rw.RemoveAtom(rem_idx)

        map_to_new = {
            rw.GetAtomWithIdx(i).GetAtomMapNum() - 1: i
            for i in range(rw.GetNumAtoms())
            if rw.GetAtomWithIdx(i).GetAtomMapNum() > 0
        }

        for r in ic_rings:
            _, m1_old, m2_old, _ = r
            m1 = map_to_new.get(m1_old)
            m2 = map_to_new.get(m2_old)
            if m1 is None or m2 is None:
                continue
            if mode == "IC-0H":
                pass
            elif mode == "IC-monoF":
                nf = rw.AddAtom(Chem.Atom(9))
                rw.AddBond(m1, nf, Chem.BondType.SINGLE)
            elif mode == "IC-2F":
                nf1 = rw.AddAtom(Chem.Atom(9))
                nf2 = rw.AddAtom(Chem.Atom(9))
                rw.AddBond(m1, nf1, Chem.BondType.SINGLE)
                rw.AddBond(m2, nf2, Chem.BondType.SINGLE)
            elif mode == "IC-monoCl":
                ncl = rw.AddAtom(Chem.Atom(17))
                rw.AddBond(m1, ncl, Chem.BondType.SINGLE)
            elif mode == "IC-2Cl":
                ncl1 = rw.AddAtom(Chem.Atom(17))
                ncl2 = rw.AddAtom(Chem.Atom(17))
                rw.AddBond(m1, ncl1, Chem.BondType.SINGLE)
                rw.AddBond(m2, ncl2, Chem.BondType.SINGLE)
            elif mode == "IC-Me":
                nc = rw.AddAtom(Chem.Atom(6))
                rw.AddBond(m1, nc, Chem.BondType.SINGLE)

        for i in range(rw.GetNumAtoms()):
            rw.GetAtomWithIdx(i).SetAtomMapNum(0)

        try:
            out_mol = rw.GetMol()
            Chem.SanitizeMol(out_mol)
            return Chem.MolToSmiles(out_mol, canonical=True)
        except Exception:
            return None

    specs = [
        ("IC-Me (甲基端基 · 浅LUMO高Voc)", "IC-Me"),
        ("IC-0H (无卤端基 · 基准对照)", "IC-0H"),
        ("IC-monoF (单氟端基 · 平衡Voc/Jsc)", "IC-monoF"),
        ("IC-2F (双氟端基 · 强静电锁合)", "IC-2F"),
        ("IC-monoCl (单氯端基 · 红移吸收)", "IC-monoCl"),
        ("IC-2Cl (双氯端基 · 窄带隙高Jsc)", "IC-2Cl"),
    ]
    base_canon = Chem.MolToSmiles(a_mol, canonical=True)
    analogs: List[Dict[str, str]] = [
        {"variant": "当前输入受体 (Current Input)", "code": "CURRENT", "smiles": base_canon}
    ]
    seen_smis = {Chem.MolToSmiles(a_mol, canonical=True, isomericSmiles=False)}
    for label, code in specs:
        smi = _strip_and_substitute(code)
        if smi:
            m_chk = Chem.MolFromSmiles(smi)
            if m_chk is not None:
                fl = Chem.MolToSmiles(m_chk, canonical=True, isomericSmiles=False)
                tag = label if fl not in seen_smis else f"{label} [与当前骨架一致]"
                if fl not in seen_smis:
                    seen_smis.add(fl)
                    analogs.append({"variant": tag, "code": code, "smiles": smi})
    return analogs
