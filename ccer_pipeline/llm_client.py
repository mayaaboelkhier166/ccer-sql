# ===========================================
# CCER Pipeline - LLM Client
# ===========================================

import re
from typing import List
from groq import Groq

from .cache import LLMCache


class LLMClient:
    """
    Wrapper for LLM calls (Groq/Kimi) with integrated caching.
    Handles tag generation and concept extraction.
    """
    
    def __init__(
        self,
        api_key: str,
        model: str = "moonshotai/kimi-k2-instruct-0905",
        cache: LLMCache = None,
    ):
        self.client = Groq(api_key=api_key)
        self.model = model
        self.cache = cache or LLMCache(enabled=False)
    
    def _chat(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.3,
        max_tokens: int = 256,
    ) -> str:
        """Raw LLM chat call."""
        completion = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_completion_tokens=max_tokens,
            top_p=0.95,
        )
        return completion.choices[0].message.content.strip()
    
    # ----- Heuristic Fallbacks -----
    
    @staticmethod
    def _extract_tags_heuristic(table_name: str, columns: List[str]) -> List[str]:
        """Cheap fallback tag generator using table/column names."""
        tokens: List[str] = []
        
        def split_name(name: str) -> List[str]:
            parts = re.split(r"[_\s]+", name)
            out: List[str] = []
            for p in parts:
                out.extend(re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", p))
            return [x.lower() for x in out if x]
        
        tokens.extend(split_name(table_name))
        for c in columns:
            tokens.extend(split_name(c))
        
        tokens = sorted(set(t for t in tokens if len(t) > 2))
        return tokens[:8]
    
    # ----- Table Tags -----
    
    def generate_table_tags(
        self,
        table_name: str,
        columns: List[str],
        column_descriptions: List[str] = None,
        max_tags: int = 8,
    ) -> List[str]:
        """Generate semantic tags for a table (cached)."""
        # Check cache first
        cached = self.cache.get_table_tags(table_name, columns)
        if cached is not None:
            return cached
        
        # Build prompt
        col_descs = column_descriptions or [""] * len(columns)
        cols_str = ", ".join(
            f"{c} ({d})" if d else c
            for c, d in zip(columns, col_descs)
        )
        
        system_prompt = (
            "You are an expert SQL schema tagging assistant.\n"
            "Given a table name and its columns, produce 3-8 short, high-level tags "
            "describing what this table is ABOUT (entities, domain, metrics, time, etc.).\n"
            "IMPORTANT: Be extremely sensitive to metrics and specific categories like 'funding', 'meals', 'grants', 'financial aid', 'demographics', 'test scores', and 'enrollment'.\n"
            "If the table contains data about assistance, financial support, or performance metrics, "
            "ensure tags like 'funding', 'financials', 'support', 'performance', or 'eligibility' are included if relevant.\n"
            "Return ONLY a comma-separated list of tags, no explanations."
        )
        user_prompt = f"Table name: {table_name}\nColumns: {cols_str}\nTags:"
        
        try:
            text = self._chat(system_prompt, user_prompt, temperature=0.3, max_tokens=128)
            tags = [t.strip() for t in text.replace("\n", " ").split(",") if t.strip()]
            if not tags:
                raise ValueError("Empty tag list")
            tags = tags[:max_tags]
        except Exception:
            tags = self._extract_tags_heuristic(table_name, columns)
        
        # Cache result
        self.cache.set_table_tags(table_name, columns, tags)
        return tags
    
    # ----- Question Tags -----
    
    def generate_query_tags(
        self,
        question: str,
        max_tags: int = 8,
    ) -> List[str]:
        """Generate tags for a question (cached)."""
        # Check cache first
        cached = self.cache.get_question_tags(question)
        if cached is not None:
            return cached
        
        system_prompt = (
            "You are an expert Text-to-SQL assistant.\n"
            "Given a natural language question about a database, produce 3-8 short ENGLISH tags "
            "capturing the main entities, metrics, filters, and time constraints.\n"
            "IMPORTANT: Even if the question is in Arabic or another language, "
            "your tags MUST be in English. Translate concepts to English.\n"
            "Return ONLY a comma-separated list of English tags, no explanations."
        )
        user_prompt = f"Question: {question}\nEnglish Tags:"
        
        try:
            text = self._chat(system_prompt, user_prompt, temperature=0.3, max_tokens=128)
            tags = [t.strip() for t in text.replace("\n", " ").split(",") if t.strip()]
            if not tags:
                raise ValueError("Empty tag list")
            tags = tags[:max_tags]
        except Exception:
            tags = self._extract_tags_heuristic("question", [question])
        
        # Cache result
        self.cache.set_question_tags(question, tags)
        return tags
    
    # ----- Concept Extraction -----
    
    def extract_concepts(
        self,
        question: str,
        max_concepts: int = 12,
    ) -> List[str]:
        """Extract information needs from a question (cached)."""
        # Check cache first
        cached = self.cache.get_concepts(question)
        if cached is not None:
            return cached
        
        system_prompt = (
            "You are an expert Text-to-SQL analyst.\n"
            "Given a natural language question about a database, identify the distinct "
            "information needs required to answer it. These can be entities, metrics, "
            "filters/conditions, and group-by dimensions.\n"
            "Return 4-12 short phrases, ONE PER LINE, with no numbering and no extra text."
        )
        user_prompt = f"Question: {question}\nConcepts:"
        
        try:
            text = self._chat(system_prompt, user_prompt, temperature=0.2, max_tokens=256)
            lines = [ln.strip(" -•\t") for ln in text.splitlines() if ln.strip()]
            concepts = [ln for ln in lines if ln]
            if not concepts:
                raise ValueError("Empty concept list")
            concepts = concepts[:max_concepts]
        except Exception:
            concepts = self.generate_query_tags(question)[:max_concepts]
        
        # Cache result
        self.cache.set_concepts(question, concepts)
        return concepts
    
    # ----- Profile Summarization -----
    
    def summarize_column_profile(
        self,
        table_name: str,
        column_name: str,
        bird_description: str,
        profile_text: str,
        max_tokens: int = 128,
    ) -> str:
        """
        Generate an enhanced column description by summarizing profiling data.
        
        Inspired by AT&T's approach: LLM interprets raw profile stats in context
        of table/column names to infer meaning.
        
        Args:
            table_name: Name of the table
            column_name: Name of the column
            bird_description: Original BIRD metadata (may be empty)
            profile_text: Raw profiling stats from DatabaseProfiler
            max_tokens: Max tokens for response
            
        Returns:
            Enhanced column description
        """
        # Check cache first
        cache_key = f"{table_name}.{column_name}"
        cached = self.cache.get_profile_summary(cache_key)
        if cached is not None:
            return cached
        
        # Build context-aware prompt with EXPLICIT length constraint
        system_prompt = (
            "You are a database documentation expert.\n"
            "Given a table name, column name, existing description (if any), and profiling statistics,\n"
            "generate a VERY SHORT description (MAX 30 words) of what this column contains.\n"
            "Focus on: meaning, data format, and key patterns.\n"
            "IMPORTANT: Keep it under 30 words. Be concise. No bullet points.\n"
            "Return ONLY the description, no extra text."
        )
        
        existing_desc = f"Existing description: {bird_description}\n" if bird_description else ""
        
        user_prompt = f"""Table: {table_name}
Column: {column_name}
{existing_desc}
Profile Statistics:
{profile_text}

Enhanced description:"""
        
        try:
            summary = self._chat(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=0.2,
                max_tokens=max_tokens,
            )
            
            # Clean up response
            summary = summary.strip()
            if not summary:
                summary = bird_description or column_name
                
        except Exception:
            # Fall back to original description
            summary = bird_description or column_name
        
        # Cache result
        self.cache.set_profile_summary(cache_key, summary)
        return summary
    
    # ----- Arabic Table Tags -----
    
    def generate_arabic_table_tags(
        self,
        table_name: str,
        columns: List[str],
        arabic_columns: List[str] = None,
        column_descriptions: List[str] = None,
        arabic_descriptions: List[str] = None,
        max_tags: int = 8,
    ) -> List[str]:
        """Generate Arabic semantic tags for a table (cached)."""
        cached = self.cache.get_arabic_table_tags(table_name, columns)
        if cached is not None:
            return cached
        
        # Use Arabic column names if available, else English
        display_cols = arabic_columns or columns
        ar_descs = arabic_descriptions or column_descriptions or [""] * len(columns)
        
        cols_str = ", ".join(
            f"{c} ({d})" if d else c
            for c, d in zip(display_cols, ar_descs)
        )
        
        system_prompt = (
            "أنت مساعد خبير في وسم مخططات قواعد البيانات.\n"
            "بالنظر إلى اسم جدول وأعمدته، أنتج 3-8 وسوم عربية قصيرة وعالية المستوى "
            "تصف موضوع الجدول (الكيانات، المجال، المقاييس، الوقت، إلخ).\n"
            "هام: كن حساساً جداً للمقاييس والفئات المحددة مثل 'التمويل' (funding)، 'الوجبات' (meals)، 'المنح'، 'المساعدات المالية'، 'الديموغرافيا'، 'نتائج الاختبارات'، و'التسجيل'.\n"
            "إذا كان الجدول يحتوي على بيانات حول المساعدات أو الدعم المالي أو مقاييس الأداء، فتأكد من تضمين وسوم مثل 'تمويل'، 'مالية'، 'دعم'، 'أداء'، أو 'أهلية' إذا كانت ذات صلة.\n"
            "أعد فقط قائمة مفصولة بفواصل من الوسوم بالعربية، بدون شرح."
        )
        user_prompt = f"اسم الجدول: {table_name}\nالأعمدة: {cols_str}\nالوسوم:"
        
        try:
            text = self._chat(system_prompt, user_prompt, temperature=0.3, max_tokens=128)
            tags = [t.strip() for t in text.replace("\n", " ").split(",") if t.strip()]
            if not tags:
                raise ValueError("Empty Arabic tag list")
            tags = tags[:max_tags]
        except Exception:
            # Fallback: generate English tags and return them
            tags = self.generate_table_tags(table_name, columns, column_descriptions, max_tags)
        
        self.cache.set_arabic_table_tags(table_name, columns, tags)
        return tags
    
    # ----- Arabic Question Tags -----
    
    def generate_arabic_query_tags(
        self,
        question: str,
        max_tags: int = 8,
    ) -> List[str]:
        """Generate Arabic tags for an Arabic question (cached)."""
        cached = self.cache.get_arabic_question_tags(question)
        if cached is not None:
            return cached
        
        system_prompt = (
            "أنت مساعد خبير في تحويل النصوص إلى SQL.\n"
            "بالنظر إلى سؤال باللغة العربية عن قاعدة بيانات، أنتج 3-8 وسوم عربية قصيرة "
            "تلتقط الكيانات الرئيسية والمقاييس والفلاتر والقيود الزمنية.\n"
            "أعد فقط قائمة مفصولة بفواصل من الوسوم بالعربية، بدون شرح."
        )
        user_prompt = f"السؤال: {question}\nالوسوم:"
        
        try:
            text = self._chat(system_prompt, user_prompt, temperature=0.3, max_tokens=128)
            tags = [t.strip() for t in text.replace("\n", " ").split(",") if t.strip()]
            if not tags:
                raise ValueError("Empty Arabic tag list")
            tags = tags[:max_tags]
        except Exception:
            tags = self.generate_query_tags(question, max_tags)
        
        self.cache.set_arabic_question_tags(question, tags)
        return tags
    
    # ----- Arabic Concepts -----
    
    def extract_arabic_concepts(
        self,
        question: str,
        max_concepts: int = 12,
    ) -> List[str]:
        """Extract Arabic information needs from an Arabic question (cached)."""
        cached = self.cache.get_arabic_concepts(question)
        if cached is not None:
            return cached
        
        system_prompt = (
            "أنت محلل خبير في تحويل النصوص إلى SQL.\n"
            "بالنظر إلى سؤال باللغة العربية عن قاعدة بيانات، حدد احتياجات المعلومات المميزة "
            "المطلوبة للإجابة عليه. يمكن أن تكون كيانات أو مقاييس أو فلاتر/شروط أو أبعاد تجميع.\n"
            "أعد 4-12 عبارة قصيرة بالعربية، واحدة في كل سطر، بدون ترقيم وبدون نص إضافي."
        )
        user_prompt = f"السؤال: {question}\nالمفاهيم:"
        
        try:
            text = self._chat(system_prompt, user_prompt, temperature=0.2, max_tokens=256)
            lines = [ln.strip(" -•\t") for ln in text.splitlines() if ln.strip()]
            concepts = [ln for ln in lines if ln]
            if not concepts:
                raise ValueError("Empty Arabic concept list")
            concepts = concepts[:max_concepts]
        except Exception:
            concepts = self.generate_arabic_query_tags(question)[:max_concepts]
        
        self.cache.set_arabic_concepts(question, concepts)
        return concepts

