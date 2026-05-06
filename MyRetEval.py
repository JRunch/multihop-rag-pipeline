import os, json

def calculate_metrics(retrieved_lists, gold_lists):
    hits_at_10_count = 0
    hits_at_4_count = 0
    map_at_10_list = []
    mrr_list = []
    precision_1_list = []
    precision_5_list = []
    precision_10_list = []

    for retrieved, gold in zip(retrieved_lists, gold_lists):
        hits_at_10_flag = False
        hits_at_4_flag = False
        average_precision_sum = 0
        first_relevant_rank = None
        find_gold = []

        gold = [item.replace(" ", "").replace("\n", "") for item in gold]
        retrieved = [item.replace(" ", "").replace("\n", "") for item in retrieved]
    
        for rank, retrieved_item in enumerate(retrieved[:11], start=1):
            if any(gold_item in retrieved_item for gold_item in gold):
                if rank <= 10:
                    hits_at_10_flag = True
                    if first_relevant_rank is None:
                        first_relevant_rank = rank
                    if rank <= 4:
                        hits_at_4_flag = True
                    # Compute precision at this rank for this query
                    count = 0
                    for gold_item in gold:
                        if gold_item in retrieved_item and not gold_item in find_gold:
                            count =  count + 1
                            find_gold.append(gold_item)
                    precision_at_rank = count / rank
                    average_precision_sum += precision_at_rank

        # Calculate precision and recall for this query
        # Precision@K = relevant docs in top K / K
        # Recall@K = relevant docs in top K / total relevant docs
        
        # Count relevant documents found in top K
        relevant_at_1 = len([item for item in retrieved[:1] if any(gold_item in item for gold_item in gold)])
        relevant_at_5 = len([item for item in retrieved[:5] if any(gold_item in item for gold_item in gold)])
        relevant_at_10 = len([item for item in retrieved[:10] if any(gold_item in item for gold_item in gold)])
        
        # Calculate precision
        precision_1 = relevant_at_1 / 1 if len(retrieved) >= 1 else 0
        precision_5 = relevant_at_5 / 5 if len(retrieved) >= 5 else relevant_at_5 / len(retrieved)
        precision_10 = relevant_at_10 / 10 if len(retrieved) >= 10 else relevant_at_10 / len(retrieved)

        # Calculate metrics for this query
        hits_at_10_count += int(hits_at_10_flag)
        hits_at_4_count += int(hits_at_4_flag)
        map_at_10_list.append(average_precision_sum / min(len(gold), 10))
        mrr_list.append(1 / first_relevant_rank if first_relevant_rank else 0)
        precision_1_list.append(precision_1)
        precision_5_list.append(precision_5)
        precision_10_list.append(precision_10)

    # Calculate average metrics over all queries
    hits_at_10 = hits_at_10_count / len(gold_lists)
    hits_at_4 = hits_at_4_count / len(gold_lists)
    map_at_10 = sum(map_at_10_list) / len(gold_lists)
    mrr_at_10 = sum(mrr_list) / len(gold_lists)
    precision_1 = sum(precision_1_list) / len(gold_lists)
    precision_5 = sum(precision_5_list) / len(gold_lists)
    precision_10 = sum(precision_10_list) / len(gold_lists)

    return {
        'Hits@10': hits_at_10,
        'Hits@4': hits_at_4,
        'MAP@10': map_at_10,
        'MRR@10': mrr_at_10,
        'Precision@1': precision_1,
        'Precision@5': precision_5,
        'Precision@10': precision_10,
    }


def main_eval(file_name):
    print(f'For file: {file_name}')
    with open(file_name, 'r') as file:
        data = json.load(file)
    retrieved_lists = []
    gold_lists  = []

    for d in data:
        if d['question_type'] == 'null_query':
            continue
        retrieved_lists.append([m['text'] for m in d['retrieval_list']])
        gold_lists.append([m['fact'] for m in d['gold_list']])     

    # Calculate metrics
    metrics = calculate_metrics(retrieved_lists, gold_lists)

    # Print the metrics
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
        
    print('-'*20)

if __name__ == '__main__':
    # List of all ranker and reranker output files to evaluate
    output_files = [
        # Ranker A: llm-embedder
        'output/llm-embedder-ranker.json',
        # Ranker B: bge-large-en-v1.5
        'output/bge-large-en-v1.5-ranker.json', 
        # Ranker C: bge-m3
        'output/bge-m3-ranker.json',
        # Reranker A: llm-embedder + bge-reranker-base
        'output/bge-reranker-base.json',
        # Reranker B: bge-large-en-v1.5 + bge-reranker-large
        'output/bge-reranker-large.json'
    ]
    
    print("Evaluating all ranker and reranker models...")
    print("=" * 60)
    
    for filename in output_files:
        try:
            main_eval(filename)
        except FileNotFoundError:
            print(f"File not found: {filename}")
            print("Make sure to run the corresponding ranker/reranker script first.")
            print('-' * 20)
        except Exception as e:
            print(f"Error evaluating {filename}: {str(e)}")
            print('-' * 20)
