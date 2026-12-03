import json
import re
from openai import OpenAI

from app.core.config import settings


class VisionAssessmentService:
    """多模态售后定损服务：分析用户上传的商品破损/坏果凭证图片"""

    def __init__(self) -> None:
        self.api_key = settings.VLM_API_KEY
        if not self.api_key and "siliconflow" in settings.VLM_BASE_URL:
            self.api_key = settings.EMBEDDING_API_KEY
        self.base_url = settings.VLM_BASE_URL
        self.model = settings.VLM_MODEL_NAME

    def assess_image(self, image_data_url: str, user_note: str = "") -> dict:
        if not self.api_key:
            return {
                "success": False,
                "is_quality_issue": False,
                "summary": "未配置视觉模型 API Key，请直接文字描述商品情况或转人工核验。",
            }

        client = OpenAI(api_key=self.api_key, base_url=self.base_url, timeout=30.0)
        prompt = (
            "你是电商售后定损审核员。请仔细观察用户上传的商品照片，结合用户说明判断是否存在真实的质量问题、破损、裂痕或生鲜腐烂变质。\n"
            "严格返回 JSON（不要输出多余文字）：\n"
            '{"item_desc": "图片中的物品", "is_damaged": true/false, "severity": "无异常|轻微瑕疵|明显破损变质", '
            '"is_quality_issue": true/false, "summary": "30字以内的客观定损结论"}\n'
            f"用户文字说明：{user_note or '无'}"
        )
        try:
            resp = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": image_data_url}},
                        ],
                    }
                ],
                temperature=0.1,
            )
            raw = resp.choices[0].message.content or ""
            match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
            parsed = json.loads(match.group(0)) if match else {}
            return {
                "success": True,
                "item_desc": parsed.get("item_desc", "商品"),
                "is_damaged": bool(parsed.get("is_damaged", False)),
                "severity": parsed.get("severity", "待人工核实"),
                "is_quality_issue": bool(parsed.get("is_quality_issue", False)),
                "summary": parsed.get("summary", raw[:80]),
            }
        except Exception as exc:
            return {
                "success": False,
                "is_quality_issue": False,
                "summary": f"多模态识图服务暂不可用（{exc}），已保留凭证等待人工复核。",
            }
