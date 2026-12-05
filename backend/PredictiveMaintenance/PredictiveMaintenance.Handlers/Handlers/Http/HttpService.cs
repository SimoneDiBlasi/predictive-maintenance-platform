using System;
using System.Collections.Generic;
using System.ComponentModel.Design;
using System.Net.Http.Json;
using System.Text;
using PredictiveMaintenance.Core.Interfaces.Http;

namespace PredictiveMaintenance.Handlers.Handlers.Http
{
    /// <summary>
    /// Provides centralized HTTP communication with an external service.
    /// </summary>
    public sealed class HttpService : IHttpService
    {
        private readonly HttpClient _httpClient;

        /// <summary>
        /// Initializes a new instance of the <see cref="HttpService"/> class.
        /// </summary>
        public HttpService(HttpClient httpClient)
        {
            _httpClient = httpClient;
        }


        public async Task<TResponse?> GetAsync<TResponse>(string endpoint, CancellationToken cancellationToken = default)
        {
            using var response = await _httpClient.GetAsync(endpoint, cancellationToken);
            return await ReadResponseAsync<TResponse>(response, cancellationToken);
        }


        public async Task<TResponse?> PostAsync<TRequest, TResponse>(string endpoint, TRequest content, CancellationToken cancellationToken = default)
        {
            using var response = await _httpClient.PostAsJsonAsync(endpoint, content, cancellationToken);
            return await ReadResponseAsync<TResponse>(response, cancellationToken);
        }


        public async Task<TResponse?> PutAsync<TRequest, TResponse>(
            string endpoint,
            TRequest content,
            CancellationToken cancellationToken = default)
        {
            using var response = await _httpClient.PutAsJsonAsync(endpoint, content, cancellationToken);
            return await ReadResponseAsync<TResponse>(response, cancellationToken);
        }

        public async Task<TResponse?> PatchAsync<TRequest, TResponse>(string endpoint, TRequest content, CancellationToken cancellationToken = default)
        {
            using var request = new HttpRequestMessage(HttpMethod.Patch, endpoint)
            {
                Content = JsonContent.Create(content)
            };
            using var response = await _httpClient.SendAsync(request, cancellationToken);
            return await ReadResponseAsync<TResponse>(response, cancellationToken);
        }

        public async Task DeleteAsync(string endpoint, CancellationToken cancellationToken = default)
        {
            using var response = await _httpClient.DeleteAsync(endpoint, cancellationToken);
            response.EnsureSuccessStatusCode();
        }

        private static async Task<TResponse?> ReadResponseAsync<TResponse>(HttpResponseMessage response, CancellationToken cancellationToken)
        {
            response.EnsureSuccessStatusCode();

            if (response.Content.Headers.ContentLength == 0)
            {
                return default;
            }

            return await response.Content.ReadFromJsonAsync<TResponse>(cancellationToken: cancellationToken);
        }
    }
}
