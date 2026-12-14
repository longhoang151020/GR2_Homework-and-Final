from vncorenlp import VnCoreNLP
rdrsegmenter = VnCoreNLP("/mnt/data/vncorenlp/VnCoreNLP-1.2.jar", annotators="wseg", max_heap_size='-Xmx500m') 
# rdrsegmenter = VnCoreNLP("/content/drive/My Drive/BERT/SA/vncorenlp/VnCoreNLP-1.1.1.jar", annotators="wseg", max_heap_size='-Xmx500m') 

text = "Duy là thằng gay. Chính xác làvậy"

word_segmented_text = rdrsegmenter.tokenize(text) 
print(word_segmented_text)
