import os,time
import pandas as pd
from dotenv import load_dotenv
from typing import List, Tuple
from langchain_core.documents import Document
from langchain_astradb import AstraDBVectorStore
from utils.model_loader import ModelLoader
from config.config_loader import load_config
from langchain_google_genai._common import GoogleGenerativeAIError

class DataIngestion:
    """
    Data Transformation and Ingestion into AstraDB vector store
    """
    def __init__(self):
        self.model_loader=ModelLoader()
        self._load_env_variables()
        self.csv_path=self._get_csv_path()
        self.product_data=self._load_csv()
        self.config=load_config()
        
    def _load_env_variables(self):
        load_dotenv()
        
        required_vars = ["GEMINI_API_KEY", "ASTRA_DB_API_ENDPOINT", "ASTRA_DB_APPLICATION_TOKEN", "ASTRA_DB_KEYSPACE"]
        
        missing_vars = [var for var in required_vars if os.getenv(var) is None]
        if missing_vars:
            raise EnvironmentError(f"Missing environment variables: {missing_vars}")
        
        self.google_api_key = os.getenv("GEMINI_API_KEY")
        self.db_api_endpoint = os.getenv("ASTRA_DB_API_ENDPOINT")
        self.db_application_token = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
        self.db_keyspace = os.getenv("ASTRA_DB_KEYSPACE")
        
    def _get_csv_path(self):
        current_dir=os.getcwd()
        csv_path=os.path.join(current_dir,'data','flipkart_product_review.csv')
        
        if not os.path.exists(csv_path):
            raise FileNotFoundError("CSV file not found at : {csv_path}")
        
        return csv_path
    
    def _load_csv(self):
        df=pd.read_csv(self.csv_path)
        expected_columns={'product_title','rating','summary','review'}
        
        if not expected_columns.issubset(set(df.columns)):
            raise ValueError(f"CSV must contain columns: {expected_columns}")
        
        return df
    
    def transform_data(self):
        required_columns=self.product_data.columns
        required_columns=list(required_columns[1:])
        product_list=[]
        
        for index,row in self.product_data.iterrows():
            object={
                "product_name":row['product_title'],
                "product_rating":row['rating'],
                "product_summary":row['summary'],
                "product_review":row['review']
            }
            product_list.append(object)
        
        docs=[] 
        for entry in product_list:
            metadata={"product_name":entry["product_name"],"product_rating":entry["product_rating"],"product_summary":entry["product_summary"]}
            doc=Document(page_content=entry["product_review"],metadata=metadata)
            docs.append(doc)
        return docs
    
    def store_in_vector_db(self,documents: List[Document]):
        collection_name=self.config["aastra_db"]["collection_name"]
        vstore = AstraDBVectorStore(
            embedding=self.model_loader.load_embeddings(),
            collection_name=collection_name,
            api_endpoint=self.db_api_endpoint,
            token=self.db_application_token,
            namespace=self.db_keyspace,
        )
        
        docs = self.transform_data()
        print(f"Total docs: {len(docs)}")
        inserted_ids = []

        # Batch processing
        batch_size = 10
        for i in range(0, len(docs), batch_size):
            batch_docs = docs[i:i + batch_size]

            try:
                ids = vstore.add_documents(batch_docs)
                inserted_ids.extend(ids)
                print(f"Inserted batch {i // batch_size + 1}")
                
            except GoogleGenerativeAIError as e:
                if "429" in str(e):
                    print("Quota exceeded...")
                    print("Sleeping for 60 seconds...")
                    time.sleep(60)

                    # Retry once
                    ids = vstore.add_documents(batch_docs)
                    inserted_ids.extend(ids)
                    print(f"Retried batch {i // batch_size + 1}")

                else:
                    raise e
        
        return vstore,inserted_ids
    
    def run_pipeline(self):
       
        documents = self.transform_data()
        vstore, inserted_ids = self.store_in_vector_db(documents)

        # query = "Can you tell me the low budget headphone?"
        # results = vstore.similarity_search(query)

        # print(f"\nSample search results for query: '{query}'")
        # for res in results:
        #     print(f"Content: {res.page_content}\nMetadata: {res.metadata}\n")

if __name__ == "__main__":
    ingestion = DataIngestion() 
    ingestion.run_pipeline()
        