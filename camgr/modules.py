from typing import List, Tuple, Dict, Union, Optional
import sys
import hydra
from hydra import compose, initialize
from hydra.core.hydra_config import HydraConfig
import re
from sentence_transformers import SentenceTransformer, CrossEncoder, util
import nltk
from datasets import load_dataset,Dataset
import json
import string
import os
import transformers
from collections import Counter
from collections import defaultdict
import logging
from datetime import datetime
from .prompts import PromptGenerator
import torch
import numpy as np
import scipy.special
from rouge_score import rouge_scorer
import inflect
from omegaconf import OmegaConf
from tqdm import tqdm
from transformers import AutoTokenizer
from .util import FormatConverter
from .llm import LLMBackend
from omegaconf import DictConfig
from .util import logger

IDX_CONTRADICTION = 0
IDX_ENTAILMENT = 1
IDX_NEUTRAL = 2


class FactMiningModule:
    """Fact mining module with support for multiple LLM backends"""
    
    def __init__(
        self, 
        backend_type: str, 
        model_name: str,
        **backend_config
    ):
        """
        Initialize the fact mining module
        
        Args:
            backend_type: Type of LLM backend (openai, hf, llamafactory)
            model_name: Name of the model to use
            backend_config: Backend-specific configuration parameters
        """
        # Initialize LLM backend
        self.llm_backend = LLMBackend(
            backend_type=backend_type,
            model_name=model_name,
            **backend_config
        )
        
        # Initialize prompt generators
        self.prompt_generator = PromptGenerator(
            llm_type=backend_type,
            task="normal"
        )
        self.prompt_generator_extract = PromptGenerator(
            llm_type=backend_type,
            task="extract"
        )
        
        # Default sampling parameters
        self.default_sampling_params = {
            'max_tokens': 1000,
            'top_p': 1.0,
            'temperature': 0.0
        }
        
        # Fact extraction pattern
        self.fact_pattern = r'\d+\.\s([^\d]+(?:\s+[^\d]+)*)'

    def _parse_facts_from_text(self, text: str) -> List[str]:
        """Parse numbered facts with a fallback for lightly malformed outputs."""
        facts = [
            fact.strip()
            for fact in re.findall(self.fact_pattern, text)
            if fact and fact.strip()
        ]
        if facts:
            return facts

        fallback = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            line = re.sub(r"^[-*]\s+", "", line)
            line = re.sub(r"^\d+\s*[\.\)]\s*", "", line)
            line = line.strip()
            if line:
                fallback.append(line)
        return fallback
    
    async def generate_knowledges(
        self, 
        dataset: Dataset, 
        **sampling_kwargs
    ) -> List[Dict]:
        """
        Generate factual knowledge for each item in the dataset
        
        Args:
            dataset: Input dataset
            sampling_kwargs: Generation parameters to override defaults
            
        Returns:
            List of dictionaries containing facts for each item
        """
        # Generate prompts for knowledge extraction
        prompts = [
            self.prompt_generator_extract.generate_factual_knowledge(
                user_query=item['question']
            )
            for item in dataset
        ]
        
        # Generate responses using LLM backend
        merged_params = {**self.default_sampling_params, **sampling_kwargs}
        raw_results = await self.llm_backend.generate(
            prompts=prompts,
            system_prompt=self.prompt_generator.system_prompt,
            **merged_params
        )
        
        # Parse and return facts
        return [
            {
                'id': item['id'],
                'facts': re.findall(self.fact_pattern, result)
            }
            for item, result in zip(dataset, raw_results)
        ]

    async def generate_self_facts_direct(
        self,
        dataset: Dataset,
        **sampling_kwargs
    ) -> List[Dict]:
        """
        Generate self facts in one step directly from each question.

        Args:
            dataset: Input dataset
            sampling_kwargs: Generation parameters to override defaults

        Returns:
            List of dictionaries containing direct self facts for each item
        """
        prompts = [
            self.prompt_generator_extract.generate_direct_self_facts(
                user_query=item['question']
            )
            for item in dataset
        ]

        merged_params = {**self.default_sampling_params, **sampling_kwargs}
        logger.info("Generating direct self-facts...")
        raw_results = await self.llm_backend.generate(
            prompts=prompts,
            system_prompt=self.prompt_generator_extract.system_prompt,
            **merged_params
        )

        return [
            {
                'id': item['id'],
                'facts': self._parse_facts_from_text(result)
            }
            for item, result in zip(dataset, raw_results)
        ]
    
    async def generate_self_context(
        self,
        dataset: Dataset,
        knowledges: Optional[Union[Dict, List[Dict]]] = None,
        **sampling_kwargs
    ) -> List[Dict]:
        """
        Generate self-context for each item in the dataset
        
        Args:
            dataset: Input dataset
            knowledges: Optional factual knowledge to incorporate
            sampling_kwargs: Generation parameters to override defaults
            
        Returns:
            List of dictionaries containing context for each item
        """
        # Generate prompts for context generation
        prompts = []
        for item in dataset:
            if knowledges is None:
                prompt = self.prompt_generator.generate_context_directly_prompt(
                    user_query=item['question']
                )
            else:
                # Find matching knowledge for this item
                knowledge = next(
                    (k for k in knowledges if k['id'] == item['id']), 
                    None
                )
                if knowledge is None:
                    logger.warning(f"No knowledge found for item {item['id']}")
                    prompt = self.prompt_generator.generate_context_directly_prompt(
                        user_query=item['question']
                    )
                else:
                    prompt = self.prompt_generator.generate_context_by_factual_knowledge(
                        user_query=item['question'],
                        factual_knowledge=knowledge['facts']
                    )
            prompts.append(prompt)
        
        # Generate responses using LLM backend
        merged_params = {**self.default_sampling_params, **sampling_kwargs}
        logger.info(f"Generating self-contexts...")
        raw_results = await self.llm_backend.generate(
            prompts=prompts,
            system_prompt=self.prompt_generator.system_prompt,
            **merged_params
        )
        
        # Return contexts
        return [
            {'id': item['id'], 'context': result}
            for item, result in zip(dataset, raw_results)
        ]
    
    async def extract_facts(
        self,
        contexts: Union[List[Dict], Dict],
        **sampling_kwargs
    ) -> List[Dict]:
        """
        Extract facts from given contexts
        
        Args:
            contexts: List of contexts or single context dictionary
            sampling_kwargs: Generation parameters to override defaults
            
        Returns:
            List of dictionaries containing extracted facts
        """
        # Normalize input to list
        if isinstance(contexts, dict):
            contexts = [contexts]
        
        # Generate prompts for fact extraction
        prompts = [
            self.prompt_generator_extract.generate_context_extract(
                user_context=ctx['context']
            )
            for ctx in contexts
        ]
        
        # Generate responses using LLM backend
        merged_params = {**self.default_sampling_params, **sampling_kwargs}
        logger.info(f"Extracting facts...")
        raw_results = await self.llm_backend.generate(
            prompts=prompts,
            system_prompt=self.prompt_generator_extract.system_prompt,
            **merged_params
        )
        
        # Parse and return facts
        return [
            {
                'id': ctx['id'],
                'facts': re.findall(self.fact_pattern, result)
            }
            for ctx, result in zip(contexts, raw_results)
        ]

class ContextualAlignmentModule:
    def __init__(
        self,
        similarity_model: str,
        nli_model: Optional[str] = None,
        nli_device: str = "cuda",
    ):
        self.similarity_model = SentenceTransformer(similarity_model)
        self.nli_model = None
        self.idx_contradiction = IDX_CONTRADICTION
        self.idx_entailment = IDX_ENTAILMENT
        self.idx_neutral = IDX_NEUTRAL
        if nli_model:
            self.nli_model = CrossEncoder(nli_model, device=nli_device)
            self._set_nli_label_indices()

    def _set_nli_label_indices(self) -> None:
        """Read NLI label order from model config when available."""
        if self.nli_model is None:
            return
        id2label = getattr(getattr(self.nli_model, "model", None), "config", None)
        id2label = getattr(id2label, "id2label", None)
        if not id2label:
            return

        normalized = {}
        for idx, label in id2label.items():
            try:
                normalized[int(idx)] = str(label).lower()
            except (TypeError, ValueError):
                continue
        for idx, label in normalized.items():
            if "contradiction" in label:
                self.idx_contradiction = idx
            elif "entail" in label:
                self.idx_entailment = idx
            elif "neutral" in label:
                self.idx_neutral = idx

    # ------------------------------------------------------------------
    # Chunking strategies
    # ------------------------------------------------------------------
    def chunk_text(self, paragraph: str, chunk_size: int = 20) -> List[str]:
        sentences = nltk.sent_tokenize(paragraph)
        chunks: List[str] = []
        current_chunk: List[str] = []
        current_length = 0

        for sentence in sentences:
            sentence_length = len(sentence.split())
            if current_length + sentence_length > chunk_size and current_chunk:
                chunks.append(' '.join(current_chunk))
                current_chunk = []
                current_length = 0
            current_chunk.append(sentence)
            current_length += sentence_length

        if current_chunk:
            chunks.append(' '.join(current_chunk))
        return chunks

    def chunk_text_sliding_window(
        self,
        paragraph: str,
        chunk_size: int = 100,
        overlap: int = 20,
    ) -> List[str]:
        sentences = nltk.sent_tokenize(paragraph)
        chunks: List[str] = []
        current_words: List[str] = []
        current_sents: List[str] = []

        for sent in sentences:
            words = sent.split()
            if len(current_words) + len(words) > chunk_size and current_sents:
                chunks.append(" ".join(current_sents))
                overlap_sents: List[str] = []
                overlap_count = 0
                for s in reversed(current_sents):
                    s_words = s.split()
                    if overlap_count + len(s_words) <= overlap:
                        overlap_sents.insert(0, s)
                        overlap_count += len(s_words)
                    else:
                        break
                current_sents = overlap_sents
                current_words = " ".join(current_sents).split()
            current_sents.append(sent)
            current_words.extend(words)

        if current_sents:
            chunks.append(" ".join(current_sents))
        return [c for c in chunks if len(c.strip()) > 20]

    def multi_granularity_chunk(
        self,
        paragraph: str,
        granularities: List[Dict],
    ) -> Dict[str, List[str]]:
        result: Dict[str, List[str]] = {}
        for g in granularities:
            name = g["name"]
            strategy = g.get("strategy", "baseline")
            if strategy == "sliding_window":
                result[name] = self.chunk_text_sliding_window(
                    paragraph,
                    chunk_size=g.get("chunk_size", 100),
                    overlap=g.get("overlap", 20),
                )
            else:
                result[name] = self.chunk_text(
                    paragraph,
                    chunk_size=g.get("chunk_size", 20),
                )
        return result

    # ------------------------------------------------------------------
    # Cosine retrieval (per-fact top-k → global dedup, same as baseline)
    # ------------------------------------------------------------------
    def _cosine_rank(
        self,
        facts: List[str],
        chunks: List[str],
        sent_topk: int,
        chunk_topk: int,
    ) -> List[Dict]:
        if not facts or not chunks:
            return []
        chunk_emb = self.similarity_model.encode(chunks, convert_to_tensor=True, show_progress_bar=False)
        fact_emb = self.similarity_model.encode(facts, convert_to_tensor=True, show_progress_bar=False)

        candidates = []
        for i in range(len(facts)):
            scores = util.cos_sim(fact_emb[i], chunk_emb)[0].tolist()
            top = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:sent_topk]
            for idx, score in top:
                candidates.append({"chunk": chunks[idx], "score": float(score)})

        candidates.sort(key=lambda x: x["score"], reverse=True)
        seen: set = set()
        topk = []
        for c in candidates:
            if c["chunk"] in seen:
                continue
            seen.add(c["chunk"])
            topk.append(c)
            if len(topk) >= chunk_topk:
                break
        return topk

    # ------------------------------------------------------------------
    # NLI retrieval (per-fact top-k → global dedup)
    # ------------------------------------------------------------------
    def _nli_rank(
        self,
        facts: List[str],
        chunks: List[str],
        sent_topk: int,
        chunk_topk: int,
        score_mode: str = "entail_plus_contra",
        contradiction_bonus: float = 1.5,
        batch_size: int = 64,
    ) -> List[Dict]:
        if not facts or not chunks or self.nli_model is None:
            return []

        pairs = []
        pair_idx = []
        for fi, fact in enumerate(facts):
            fact = fact.strip()
            if not fact:
                continue
            for ci, chunk in enumerate(chunks):
                pairs.append([fact, chunk])
                pair_idx.append((fi, ci))
        if not pairs:
            return []

        logits = self.nli_model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        probs = scipy.special.softmax(logits, axis=1)

        fact_chunk: Dict[int, Dict[int, Dict]] = defaultdict(dict)
        for (fi, ci), p in zip(pair_idx, probs):
            ent = float(p[self.idx_entailment])
            con = float(p[self.idx_contradiction])
            neu = float(p[self.idx_neutral])
            if score_mode == "entail_only":
                score = ent
            else:
                score = ent + contradiction_bonus * con
            fact_chunk[fi][ci] = {
                "chunk": chunks[ci], "score": score,
                "entailment": ent, "contradiction": con, "neutral": neu,
            }

        candidates = []
        for fi in range(len(facts)):
            if fi not in fact_chunk:
                continue
            top = sorted(fact_chunk[fi].values(), key=lambda x: x["score"], reverse=True)[:sent_topk]
            candidates.extend(top)

        candidates.sort(key=lambda x: x["score"], reverse=True)
        seen: set = set()
        topk = []
        for c in candidates:
            if c["chunk"] in seen:
                continue
            seen.add(c["chunk"])
            topk.append({
                "chunk": c["chunk"],
                "score": round(c["score"], 6),
                "entailment": round(c.get("entailment", 0), 6),
                "contradiction": round(c.get("contradiction", 0), 6),
                "neutral": round(c.get("neutral", 0), 6),
            })
            if len(topk) >= chunk_topk:
                break
        return topk

    # ------------------------------------------------------------------
    # NLI conflict score for a set of (fact, chunk) pairs
    # ------------------------------------------------------------------
    def _compute_conflict_score(
        self,
        facts: List[str],
        chunks: List[str],
        batch_size: int = 64,
    ) -> float:
        if not facts or not chunks or self.nli_model is None:
            return 0.0
        pairs = []
        for fact in facts:
            fact = fact.strip()
            if not fact:
                continue
            for chunk in chunks:
                pairs.append([fact, chunk])
        if not pairs:
            return 0.0
        logits = self.nli_model.predict(pairs, batch_size=batch_size, show_progress_bar=False)
        probs = scipy.special.softmax(logits, axis=1)
        avg_contradiction = float(np.mean(probs[:, self.idx_contradiction]))
        avg_entailment = float(np.mean(probs[:, self.idx_entailment]))
        return avg_contradiction / (avg_entailment + avg_contradiction + 1e-8)

    # ------------------------------------------------------------------
    # CAMGR: Multi-Granularity Retrieval with pluggable fusion.
    # Default fusion is cross-granularity consistency. The NLI-based
    # conflict-aware fusion is kept as an optional ablation/plugin.
    # ------------------------------------------------------------------
    def get_camgr_topk_chunks(
        self,
        self_facts: List[Dict],
        dataset: Dataset,
        granularities: List[Dict],
        sent_topk: int = 5,
        chunk_topk: int = 5,
        retrieval_mode: str = "cosine",
        score_mode: str = "entail_plus_contra",
        contradiction_bonus: float = 1.5,
        nli_batch_size: int = 64,
        fusion_method: str = "cross_granularity",
    ) -> List[Dict]:
        facts_by_id = {str(f["id"]): f for f in self_facts}
        all_results = []

        for item in tqdm(dataset, desc="CAMGR retrieval"):
            iid = str(item["id"])
            context = FormatConverter.remove_brackets_and_content(item["context"])
            fact_entry = facts_by_id.get(iid, {})
            facts = fact_entry.get("facts", [])

            if not facts:
                all_results.append({"id": iid, "topk_chunks": [], "granularity_used": "none"})
                continue

            # --- chunk at each granularity ---
            multi_chunks = self.multi_granularity_chunk(context, granularities)

            # --- retrieve per granularity ---
            per_gran: Dict[str, List[Dict]] = {}
            for g in granularities:
                name = g["name"]
                chunks = multi_chunks[name]
                if not chunks:
                    per_gran[name] = []
                    continue
                if retrieval_mode == "nli" and self.nli_model is not None:
                    per_gran[name] = self._nli_rank(
                        facts, chunks, sent_topk, chunk_topk,
                        score_mode, contradiction_bonus, nli_batch_size,
                    )
                else:
                    per_gran[name] = self._cosine_rank(
                        facts, chunks, sent_topk, chunk_topk,
                    )

            # --- fusion ---
            if fusion_method == "conflict_aware" and self.nli_model is not None:
                fused, chosen_gran = self._conflict_aware_fusion(
                    facts, per_gran, granularities, chunk_topk, nli_batch_size,
                )
            elif fusion_method == "cross_granularity":
                fused, chosen_gran = self._cross_granularity_fusion(
                    per_gran, granularities, chunk_topk,
                )
            else:
                fused, chosen_gran = self._uniform_fusion(
                    per_gran, granularities, chunk_topk,
                )

            all_results.append({
                "id": iid,
                "topk_chunks": fused,
                "granularity_used": chosen_gran,
            })

        return all_results

    def _conflict_aware_fusion(
        self,
        facts: List[str],
        per_gran: Dict[str, List[Dict]],
        granularities: List[Dict],
        chunk_topk: int,
        nli_batch_size: int,
    ) -> Tuple[List[Dict], str]:
        gran_names = [g["name"] for g in granularities]
        fine_name = gran_names[0]
        coarse_name = gran_names[-1]

        fine_chunks = [c["chunk"] for c in per_gran.get(fine_name, [])]
        conflict_score = self._compute_conflict_score(facts, fine_chunks, nli_batch_size) if fine_chunks else 0.0

        # conflict_score ∈ [0, 1]: high → prefer fine-grained (focus on conflict evidence)
        #                          low  → prefer coarse-grained (provide full context)
        weights: Dict[str, float] = {}
        n = len(gran_names)
        for i, name in enumerate(gran_names):
            # fine-grained (i=0) gets high weight when conflict is high
            # coarse-grained (i=n-1) gets high weight when conflict is low
            fine_bias = conflict_score
            coarse_bias = 1.0 - conflict_score
            position_ratio = i / max(n - 1, 1)  # 0 for finest, 1 for coarsest
            weights[name] = (1.0 - position_ratio) * fine_bias + position_ratio * coarse_bias

        # normalize
        total_w = sum(weights.values()) or 1.0
        weights = {k: v / total_w for k, v in weights.items()}

        return self._weighted_merge(per_gran, weights, chunk_topk), f"conflict_aware(score={conflict_score:.3f})"

    def _cross_granularity_fusion(
        self,
        per_gran: Dict[str, List[Dict]],
        granularities: List[Dict],
        chunk_topk: int,
    ) -> Tuple[List[Dict], str]:
        # Chunks appearing across more granularities get a consistency bonus
        chunk_scores: Dict[str, Dict] = {}
        chunk_gran_count: Dict[str, int] = defaultdict(int)

        for g in granularities:
            name = g["name"]
            for c in per_gran.get(name, []):
                text = c["chunk"]
                if text not in chunk_scores or c["score"] > chunk_scores[text]["score"]:
                    chunk_scores[text] = dict(c)
                # check text overlap with chunks from other granularities
                for other_g in granularities:
                    if other_g["name"] == name:
                        continue
                    for oc in per_gran.get(other_g["name"], []):
                        if text in oc["chunk"] or oc["chunk"] in text:
                            chunk_gran_count[text] += 1
                            break

        for text in chunk_scores:
            consistency = 1.0 + 0.2 * chunk_gran_count.get(text, 0)
            chunk_scores[text]["score"] *= consistency

        ranked = sorted(chunk_scores.values(), key=lambda x: x["score"], reverse=True)
        return ranked[:chunk_topk], "cross_granularity"

    def _uniform_fusion(
        self,
        per_gran: Dict[str, List[Dict]],
        granularities: List[Dict],
        chunk_topk: int,
    ) -> Tuple[List[Dict], str]:
        weights = {g["name"]: 1.0 / len(granularities) for g in granularities}
        return self._weighted_merge(per_gran, weights, chunk_topk), "uniform"

    def _weighted_merge(
        self,
        per_gran: Dict[str, List[Dict]],
        weights: Dict[str, float],
        chunk_topk: int,
    ) -> List[Dict]:
        all_candidates: List[Dict] = []
        for name, w in weights.items():
            for c in per_gran.get(name, []):
                entry = dict(c)
                entry["score"] = c["score"] * w
                entry["source_granularity"] = name
                all_candidates.append(entry)

        all_candidates.sort(key=lambda x: x["score"], reverse=True)
        seen: set = set()
        topk = []
        for c in all_candidates:
            if c["chunk"] in seen:
                continue
            seen.add(c["chunk"])
            topk.append(c)
            if len(topk) >= chunk_topk:
                break
        return topk

    # ------------------------------------------------------------------
    # Original baseline methods (kept for backward compatibility)
    # ------------------------------------------------------------------
    def calculate_similarity(
        self,
        paragraph: str,
        str_list: List[str],
        top_k: int = 5,
        chunk_size: int = 50
    ):
        chunks = self.chunk_text(paragraph, chunk_size=chunk_size)
        chunk_embeddings = self.similarity_model.encode(chunks, convert_to_tensor=True, show_progress_bar=False)
        str_list_embeddings = self.similarity_model.encode(str_list, convert_to_tensor=True, show_progress_bar=False)
        results = []
        for i, string in enumerate(str_list):
            cosine_scores = util.cos_sim(str_list_embeddings[i], chunk_embeddings)
            top_results = sorted(
                enumerate(cosine_scores[0].tolist()), key=lambda x: x[1], reverse=True
            )[:top_k]
            top_chunks = [(chunks[idx], score) for idx, score in top_results]
            results.append((string, top_chunks))
        return results

    def get_topk_contextual_chunks(self, all_chunks: List[Dict], chunk_topk=5):
        all_topk_chunks = []
        for chunk in all_chunks:
            topk_chunks = []
            sorted_chunks = sorted(chunk['chunks'], key=lambda x: x['score'], reverse=True)
            seen_chunks = set()
            for sub_chunk in sorted_chunks:
                if sub_chunk['chunk'] not in seen_chunks:
                    topk_chunks.append(sub_chunk)
                    seen_chunks.add(sub_chunk['chunk'])
                if len(topk_chunks) == chunk_topk:
                    break
            all_topk_chunks.append({'id': chunk['id'], 'topk_chunks': topk_chunks})
        return all_topk_chunks

    def get_contextual_chunks(self,facts:List[Dict],dataset:Dataset,sent_topk=5,chunck_size=20):
        all_chunks = []
        for item,fact in zip(dataset,facts):
            if len(fact['facts']) == 0:
                print('No facts found')
                continue
            paragraph = FormatConverter.remove_brackets_and_content(item['context'])
            results = self.calculate_similarity(paragraph, fact['facts'], top_k=sent_topk, chunk_size=chunck_size)
            chunks = []
            for _,match in results:
                for chunk,score in match:
                    chunks.append({'chunk':chunk,'score':score})
            all_chunks.append({'id':fact['id'],'chunks':chunks})
        return all_chunks


class SelfThinkModule:
    """Self-thinking module for answer prediction with multiple LLM backends"""
    
    def __init__(
        self, 
        backend_type: str, 
        model_name: str,
        **backend_config
    ):
        """
        Initialize the self-thinking module
        
        Args:
            backend_type: Type of LLM backend (openai, hf, llamafactory)
            model_name: Name of the model to use
            backend_config: Backend-specific configuration parameters
        """
        # Initialize LLM backend
        self.llm_backend = LLMBackend(
            backend_type=backend_type,
            model_name=model_name,
            **backend_config
        )
        
        # Stage3 uses context-first prompting while Stage1 keeps the default prompts.
        self.prompt_generator_qa_cot = PromptGenerator(
            llm_type=backend_type,
            task="qa-cot",
            context_first=True,
        )
        self.prompt_generator_qa = PromptGenerator(
            llm_type=backend_type,
            task="qa",
            context_first=True,
        )
        
        # Default sampling parameters
        self.default_sampling_params = {
            'max_tokens': 1000,
            'top_p': 1.0,
            'temperature': 0.0
        }
    
    async def predict_answer_normal_cot(
        self,
        dataset: Dataset,
        facts: List[Dict],
        **sampling_kwargs
    ) -> Dict[str, str]:
        """
        Predict answers using normal chain-of-thought reasoning
        
        Args:
            dataset: Input dataset
            facts: Factual knowledge for each item
            sampling_kwargs: Generation parameters to override defaults
            
        Returns:
            Dictionary of predictions keyed by item ID
        """
        # Generate prompts
        prompts = []
        for item in dataset:
            # Find matching facts for this item
            fact_str = next(
                (' '.join([chunk['chunk'] for chunk in d['topk_chunks']]) 
                 for d in facts if d['id'] == item['id']), 
                None
            )
            
            prompts.append(
                self.prompt_generator_qa_cot.generate_qa_prompt_normal_cot(
                    context=item.get('context', ''),
                    question=item['question'],
                    options=item.get('choices'),
                    facts=fact_str
                )
            )
        
        # Generate responses
        merged_params = {**self.default_sampling_params, **sampling_kwargs}
        logger.info(f"Generating answers with normal cot")
        results = await self.llm_backend.generate(
            prompts=prompts,
            system_prompt=self.prompt_generator_qa_cot.system_prompt,
            **merged_params
        )
        
        # Return predictions
        return {item['id']: res for item, res in zip(dataset, results)}
    
    async def predict_answer_scheduled_cot(
        self,
        dataset: Dataset,
        facts: List[Dict],
        **sampling_kwargs
    ) -> Dict[str, str]:
        """
        Predict answers using scheduled chain-of-thought reasoning
        
        Args:
            dataset: Input dataset
            facts: Factual knowledge for each item
            sampling_kwargs: Generation parameters to override defaults
            
        Returns:
            Dictionary of predictions keyed by item ID
        """
        # Generate prompts
        prompts = []
        for item in dataset:
            # Find matching facts for this item
            fact_str = next(
                (' '.join([chunk['chunk'] for chunk in d['topk_chunks']]) 
                 for d in facts if d['id'] == item['id']), 
                None
            )
            
            prompts.append(
                self.prompt_generator_qa_cot.generate_qa_prompt_schedule_cot(
                    context=item.get('context', ''),
                    question=item['question'],
                    options=item.get('choices'),
                    facts=fact_str
                )
            )
        
        # Generate responses
        merged_params = {**self.default_sampling_params, **sampling_kwargs}
        logger.info(f"Generating answers with scheduled cot...")
        results = await self.llm_backend.generate(
            prompts=prompts,
            system_prompt=self.prompt_generator_qa_cot.system_prompt,
            **merged_params
        )
        
        # Return predictions
        return {item['id']: res for item, res in zip(dataset, results)}
    
    async def predict_answer_wo_cot(
        self,
        dataset: Dataset,
        facts: List[Dict],
        **sampling_kwargs
    ) -> Dict[str, str]:
        """
        Predict answers without chain-of-thought reasoning
        
        Args:
            dataset: Input dataset
            facts: Factual knowledge for each item
            sampling_kwargs: Generation parameters to override defaults
            
        Returns:
            Dictionary of predictions keyed by item ID
        """
        # Generate prompts
        prompts = []
        for item in dataset:
            # Find matching facts for this item
            fact_str = next(
                (' '.join([chunk['chunk'] for chunk in d['topk_chunks']]) 
                 for d in facts if d['id'] == item['id']), 
                None
            )
            
            prompts.append(
                self.prompt_generator_qa.generate_qa_prompt(
                    context=item.get('context', ''),
                    question=item['question'],
                    options=item.get('choices'),
                    facts=fact_str
                )
            )
        
        # Generate responses
        merged_params = {**self.default_sampling_params, **sampling_kwargs}
        logger.info(f"Generating answers with w/o cot...")
        results = await self.llm_backend.generate(
            prompts=prompts,
            system_prompt=self.prompt_generator_qa.system_prompt,
            **merged_params
        )
        
        # Return predictions
        return {item['id']: res for item, res in zip(dataset, results)}
