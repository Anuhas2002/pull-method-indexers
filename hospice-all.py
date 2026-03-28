import logging
from typing import Optional

from azure.search.documents.indexes.models import (
    SearchIndex,
    SimpleField,
    SearchField,
    SearchFieldDataType,
    VectorSearch,
    VectorSearchProfile,
    HnswAlgorithmConfiguration,
    AzureOpenAIVectorizer,
    AzureOpenAIVectorizerParameters,
    SearchIndexerDataNoneIdentity,
    VectorSearchAlgorithmKind,
    # Data source
    SearchIndexerDataSourceConnection,
    SearchIndexerDataContainer,
    # Skillset
    SearchIndexerSkillset,
    SplitSkill,
    AzureOpenAIEmbeddingSkill,
    InputFieldMappingEntry,
    OutputFieldMappingEntry,
    SearchIndexerIndexProjection,
    SearchIndexerIndexProjectionSelector,
    SearchIndexerIndexProjectionsParameters,
    # Indexer
    SearchIndexer,
    IndexingParameters,
    IndexingParametersConfiguration,
    FieldMapping,
)

from app.connectors.azure_search import AZURE_SEARCH_CONNECTOR
from azure.core.exceptions import ResourceNotFoundError
from config.settings import settings


class HospiceIndexerService:
    """
    Service for creating and managing pull-based Azure AI Search indexers
    for Hospice Global and Hospice Provider databases.
    
    Pipeline: Blob Storage -> Data Source -> Skillset (Split + Embed) -> Indexer -> Search Index
    """

    def __init__(self):
        self.indexer_client = AZURE_SEARCH_CONNECTOR.get_indexer_client()
        self.index_client = AZURE_SEARCH_CONNECTOR.get_index_client()

    # =========================================================================
    # HOSPICE GLOBAL INDEXER
    # =========================================================================

    def setup_hospice_global_indexer(self):
        """
        Creates the full indexer pipeline for hospice global knowledgebase:
        1. Data source -> blob container
        2. Index -> search index schema
        3. Skillset -> text splitting + embedding
        4. Indexer -> ties everything together with schedule
        """
        datasource_name = "hospice-global-datasource"
        skillset_name = "hospice-global-skillset"
        index_name = settings.HOSPICE_GLOBAL_INDEX_NAME
        indexer_name = "hospice-global-indexer"

        logging.info("Setting up Hospice Global indexer pipeline...")




        # Step 1: Data Source
        self._create_blob_data_source(
            datasource_name=datasource_name,
            container_name=settings.AZURE_HOSPICE_GLOBAL_CONTAINER_NAME,
        )
        
        self._reset_index_if_exists(index_name)
        
        # Step 2: Index
        self._create_hospice_global_index(index_name=index_name)

        # Step 3: Skillset
        self._create_skillset(
            skillset_name=skillset_name,
            index_name=index_name,
            vectorizer_name="hospice-global-vectorizer",
            extra_projection_mappings=[
                InputFieldMappingEntry(name="level", source="/document/level"),
                InputFieldMappingEntry(name="state", source="/document/state"),
                InputFieldMappingEntry(name="category", source="/document/category"),
            ]
        )

        # Step 4: Indexer
        self._create_indexer(
            indexer_name=indexer_name,
            datasource_name=datasource_name,
            skillset_name=skillset_name,
            index_name=index_name,
            field_mappings=[
                FieldMapping(source_field_name="metadata_storage_name", target_field_name="source_name"),
                FieldMapping(source_field_name="metadata_storage_path", target_field_name="source_path"),
                FieldMapping(source_field_name="level", target_field_name="level"),
                FieldMapping(source_field_name="state", target_field_name="state"),
                FieldMapping(source_field_name="category", target_field_name="category"),
            ],
        )

        logging.info("Hospice Global indexer pipeline setup complete.")
        return {"status": "success", "message": "Hospice Global indexer pipeline created."}

    # =========================================================================
    # HOSPICE PROVIDER INDEXER
    # =========================================================================

    def setup_hospice_provider_indexer(self):
        """
        Creates the full indexer pipeline for hospice provider knowledgebase.
        """
        datasource_name = "hospice-provider-datasource"
        skillset_name = "hospice-provider-skillset"
        index_name = settings.HOSPICE_PROVIDER_INDEX_NAME
        indexer_name = "hospice-provider-indexer"

        logging.info("Setting up Hospice Provider indexer pipeline...")

        # Step 1: Data Source
        self._create_blob_data_source(
            datasource_name=datasource_name,
            container_name=settings.HOSPICE_UNIFIED_PROVIDER_BLOB_CONTAINER_NAME,
        )

        self._reset_index_if_exists(index_name)  # 👈 MISSING — add this

        # Step 2: Index
        self._create_hospice_provider_index(index_name=index_name)

        # Step 3: Skillset
        self._create_skillset(
            skillset_name=skillset_name,
            index_name=index_name,
            vectorizer_name="hospice-provider-vectorizer",
            extra_projection_mappings=[
                InputFieldMappingEntry(name="provider_id", source="/document/provider_id"),
                InputFieldMappingEntry(name="branch_ccn", source="/document/branch_ccn"),
                InputFieldMappingEntry(name="document_scope", source="/document/document_scope"),
                InputFieldMappingEntry(name="category", source="/document/category"),
            ]
        )

        # Step 4: Indexer
        self._create_indexer(
            indexer_name=indexer_name,
            datasource_name=datasource_name,
            skillset_name=skillset_name,
            index_name=index_name,
            field_mappings=[
                FieldMapping(source_field_name="metadata_storage_name", target_field_name="source_name"),
                FieldMapping(source_field_name="metadata_storage_path", target_field_name="source_path"),
                FieldMapping(source_field_name="provider_id", target_field_name="provider_id"),
                FieldMapping(source_field_name="branch_ccn", target_field_name="branch_ccn"),
                FieldMapping(source_field_name="document_scope", target_field_name="document_scope"),
                FieldMapping(source_field_name="category", target_field_name="category"),
            ],
        )

        logging.info("Hospice Provider indexer pipeline setup complete.")
        return {"status": "success", "message": "Hospice Provider indexer pipeline created."}

    # =========================================================================
    # INDEXER OPERATIONS
    # =========================================================================

    def run_indexer(self, indexer_name: str):
        """Manually trigger an indexer run."""
        self.indexer_client.run_indexer(indexer_name)
        logging.info(f"Indexer '{indexer_name}' triggered.")
        return {"status": "started", "message": f"Indexer '{indexer_name}' run triggered."}

    def get_indexer_status(self, indexer_name: str):
        """Get the current status of an indexer."""
        status = self.indexer_client.get_indexer_status(indexer_name)
        
        last_result = status.last_result
        result_info = None
        if last_result:
            result_info = {
                "status": str(last_result.status) if last_result.status else None,
                "error_message": last_result.error_message,
                "item_count": last_result.item_count,
                "failed_item_count": last_result.failed_item_count,
                "start_time": last_result.start_time.isoformat() if last_result.start_time else None,
                "end_time": last_result.end_time.isoformat() if last_result.end_time else None,
            }

        return {
            "indexer_name": indexer_name,
            "status": str(status.status) if status.status else None,
            "last_result": result_info,
        }

    def delete_indexer_pipeline(self, indexer_name: str, datasource_name: str, skillset_name: str):
        """Delete an indexer and its associated data source and skillset."""
        try:
            self.indexer_client.delete_indexer(indexer_name)
            logging.info(f"Deleted indexer: {indexer_name}")
        except Exception as e:
            logging.warning(f"Could not delete indexer '{indexer_name}': {e}")

        try:
            self.indexer_client.delete_skillset(skillset_name)
            logging.info(f"Deleted skillset: {skillset_name}")
        except Exception as e:
            logging.warning(f"Could not delete skillset '{skillset_name}': {e}")

        try:
            self.indexer_client.delete_data_source_connection(datasource_name)
            logging.info(f"Deleted data source: {datasource_name}")
        except Exception as e:
            logging.warning(f"Could not delete data source '{datasource_name}': {e}")

        return {"status": "success", "message": f"Deleted indexer pipeline: {indexer_name}"}

    # =========================================================================
    # PRIVATE HELPERS
    # =========================================================================

    def _create_blob_data_source(self, datasource_name: str, container_name: str):
        """Create or update a blob data source connection using Managed Identity."""

        # Build the connection string for managed identity
        connection_string = f"ResourceId=/subscriptions/{settings.AZURE_SUBSCRIPTION_ID}/resourceGroups/{settings.AZURE_RESOURCE_GROUP}/providers/Microsoft.Storage/storageAccounts/{settings.STORAGE_ACCOUNT_NAME};"

        data_source = SearchIndexerDataSourceConnection(
            name=datasource_name,
            type="azureblob",
            connection_string=connection_string,
            container=SearchIndexerDataContainer(name=container_name),
        )

        self.indexer_client.create_or_update_data_source_connection(data_source)
        logging.info(f"Data source '{datasource_name}' created/updated for container '{container_name}'.")

    def _create_hospice_global_index(self, index_name: str):
        """Create the search index schema for hospice global documents."""

        vectorizer = AzureOpenAIVectorizer(
            vectorizer_name="hospice-global-vectorizer",
            kind="azureOpenAI",
            parameters=AzureOpenAIVectorizerParameters(
                resource_url=settings.AZURE_OPENAI_ENDPOINT,
                deployment_name=settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
                model_name=settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
                auth_identity=SearchIndexerDataNoneIdentity(),
            ),
        )

        vector_search = VectorSearch(
            profiles=[
                VectorSearchProfile(
                    name="hospice-global-vector-profile",
                    algorithm_configuration_name="hospice-global-hnsw",
                    vectorizer_name="hospice-global-vectorizer",
                )
            ],
            algorithms=[
                HnswAlgorithmConfiguration(
                    name="hospice-global-hnsw",
                    kind=VectorSearchAlgorithmKind.HNSW,
                )
            ],
            vectorizers=[vectorizer],
        )

        index_schema = SearchIndex(
            name=index_name,
            fields=[
                # Keys
                SearchField(name="chunk_id", type=SearchFieldDataType.String, key=True, filterable=True, analyzer_name="keyword"),
                SimpleField(name="parent_id", type=SearchFieldDataType.String, filterable=True),
                # Metadata from blob
                SimpleField(name="level", type=SearchFieldDataType.String, filterable=True),
                SimpleField(name="state", type=SearchFieldDataType.String, filterable=True),
                SimpleField(name="category", type=SearchFieldDataType.String, filterable=True),
                SimpleField(name="source_name", type=SearchFieldDataType.String, filterable=True),
                SimpleField(name="source_path", type=SearchFieldDataType.String, filterable=True),
                # Searchable content
                SearchField(name="title", type=SearchFieldDataType.String, searchable=True),
                SearchField(name="content", type=SearchFieldDataType.String, searchable=True),
                # Vector field
                SearchField(
                    name="content_vector",
                    type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                    searchable=True,
                    vector_search_dimensions=1536,
                    vector_search_profile_name="hospice-global-vector-profile",
                ),
            ],
            vector_search=vector_search,
        )

        self.index_client.create_or_update_index(index_schema)
        logging.info(f"Index '{index_name}' created/updated.")

    def _create_hospice_provider_index(self, index_name: str):
        """Create the search index schema for hospice provider documents."""

        vectorizer = AzureOpenAIVectorizer(
            vectorizer_name="hospice-provider-vectorizer",
            kind="azureOpenAI",
            parameters=AzureOpenAIVectorizerParameters(
                resource_url=settings.AZURE_OPENAI_ENDPOINT,
                deployment_name=settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
                model_name=settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
                auth_identity=SearchIndexerDataNoneIdentity(),
            ),
        )

        vector_search = VectorSearch(
            profiles=[
                VectorSearchProfile(
                    name="hospice-provider-vector-profile",
                    algorithm_configuration_name="hospice-provider-hnsw",
                    vectorizer_name="hospice-provider-vectorizer",
                )
            ],
            algorithms=[
                HnswAlgorithmConfiguration(
                    name="hospice-provider-hnsw",
                    kind=VectorSearchAlgorithmKind.HNSW,
                )
            ],
            vectorizers=[vectorizer],
        )

        index_schema = SearchIndex(
            name=index_name,
            fields=[
                # Keys
                SearchField(name="chunk_id", type=SearchFieldDataType.String, key=True, filterable=True, analyzer_name="keyword"),
                SimpleField(name="parent_id", type=SearchFieldDataType.String, filterable=True),
                # Provider metadata
                SimpleField(name="provider_id", type=SearchFieldDataType.String, filterable=True, facetable=True),
                SimpleField(name="branch_ccn", type=SearchFieldDataType.String, filterable=True, facetable=True),
                SimpleField(name="document_scope", type=SearchFieldDataType.String, filterable=True, facetable=True),
                SimpleField(name="category", type=SearchFieldDataType.String, filterable=True, facetable=True),
                SimpleField(name="source_name", type=SearchFieldDataType.String, filterable=True),
                SimpleField(name="source_path", type=SearchFieldDataType.String, filterable=True),
                # Searchable content
                SearchField(name="title", type=SearchFieldDataType.String, searchable=True),
                SearchField(name="content", type=SearchFieldDataType.String, searchable=True),
                # Vector field
                SearchField(
                    name="content_vector",
                    type=SearchFieldDataType.Collection(SearchFieldDataType.Single),
                    searchable=True,
                    vector_search_dimensions=1536,
                    vector_search_profile_name="hospice-provider-vector-profile",
                ),
            ],
            vector_search=vector_search,
        )

        self.index_client.create_or_update_index(index_schema)
        logging.info(f"Index '{index_name}' created/updated.")

    def _create_skillset(
        self,
        skillset_name: str,
        index_name: str,
        vectorizer_name: str,
        extra_projection_mappings: Optional[list] = None,
    ):
        """
        Create a skillset with:
        1. SplitSkill — chunks text (500 chars, 100 overlap)
        2. AzureOpenAIEmbeddingSkill — generates embeddings for each chunk
        
        Uses index projections to write chunks directly to the target index.
        """

        # Skill 1: Split text into chunks
        split_skill = SplitSkill(
            name="split-skill",
            description="Split document text into chunks",
            text_split_mode="pages",
            context="/document",
            maximum_page_length=500,
            page_overlap_length=200,
            inputs=[
                InputFieldMappingEntry(name="text", source="/document/content"),
            ],
            outputs=[
                OutputFieldMappingEntry(name="textItems", target_name="pages"),
            ],
        )

        # Skill 2: Generate embeddings for each chunk
        embedding_skill = AzureOpenAIEmbeddingSkill(
            name="embedding-skill",
            description="Generate embeddings using Azure OpenAI",
            context="/document/pages/*",
            resource_url=settings.AZURE_OPENAI_ENDPOINT,
            deployment_name=settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
            model_name=settings.AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
            auth_identity=SearchIndexerDataNoneIdentity(),
            inputs=[
                InputFieldMappingEntry(name="text", source="/document/pages/*"),
            ],
            outputs=[
                OutputFieldMappingEntry(name="embedding", target_name="content_vector"),
            ],
        )

        # Build projection mappings
        projection_mappings = [
            # InputFieldMappingEntry(name="chunk_id", source="/document/pages/*"),
            InputFieldMappingEntry(name="content", source="/document/pages/*"),
            InputFieldMappingEntry(name="content_vector", source="/document/pages/*/content_vector"),
            InputFieldMappingEntry(name="title", source="/document/metadata_storage_name"),
        ]

        if extra_projection_mappings:
            projection_mappings.extend(extra_projection_mappings)

        # Index projections — write chunks directly to the target index
        index_projection = SearchIndexerIndexProjection(
            selectors=[
                SearchIndexerIndexProjectionSelector(
                    target_index_name=index_name,
                    parent_key_field_name="parent_id",
                    source_context="/document/pages/*",
                    mappings=projection_mappings,
                ),
            ],
            parameters=SearchIndexerIndexProjectionsParameters(
                projection_mode="skipIndexingParentDocuments",
            ),
        )

        skillset = SearchIndexerSkillset(
            name=skillset_name,
            description=f"Skillset for {index_name}: split + embed",
            skills=[split_skill, embedding_skill],
            index_projection=index_projection,
        )

        try:
            self.indexer_client.create_or_update_skillset(skillset)
            logging.info(f"Skillset '{skillset_name}' created/updated.")
        except Exception as e:
            logging.error(f"Skillset creation failed. Full error: {e}")
            if hasattr(e, 'response') and e.response is not None:
                try:
                    # For sync client, use .content or .text (not .text())
                    body = e.response.content.decode("utf-8")
                except Exception:
                    body = str(e.response)
                logging.error(f"Response body: {body}")
            raise
        
    def _create_indexer(
        self,
        indexer_name: str,
        datasource_name: str,
        skillset_name: str,
        index_name: str,
        field_mappings: Optional[list] = None,
    ):
        """Create or update an indexer (on-demand only, no automatic schedule)."""

        params_config = IndexingParametersConfiguration(
            parsing_mode="default",
            data_to_extract="contentAndMetadata",
            query_timeout=None  # explicitly disable
        )


        indexer = SearchIndexer(
            name=indexer_name,
            description=f"Indexer for {index_name}",
            data_source_name=datasource_name,
            skillset_name=skillset_name,
            target_index_name=index_name,
            # parameters=IndexingParameters(configuration=params_config),
            field_mappings=field_mappings or [],
        )

        self.indexer_client.create_or_update_indexer(indexer)
        logging.info(f"Indexer '{indexer_name}' created/updated (on-demand only).")


    def _reset_index_if_exists(self, index_name: str):
        """Delete index if it exists to allow clean recreation with updated schema."""
        try:
            self.index_client.delete_index(index_name)
            logging.info(f"Dropped existing index '{index_name}' for clean recreation.")
        except ResourceNotFoundError:
            logging.info(f"Index '{index_name}' does not exist yet, skipping delete.")
