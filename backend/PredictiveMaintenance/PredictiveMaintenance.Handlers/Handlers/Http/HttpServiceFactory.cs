using System;
using System.Collections.Generic;
using System.Text;
using PredictiveMaintenance.Core.Interfaces.Http;

namespace PredictiveMaintenance.Handlers.Handlers.Http;

public sealed class HttpServiceFactory : IHttpServiceFactory
{
    private readonly IHttpClientFactory _httpClientFactory;

    /// <summary>
    /// Initializes a new instance of the <see cref="HttpServiceFactory"/> class.
    /// </summary>
    public HttpServiceFactory(IHttpClientFactory httpClientFactory)
    {
        _httpClientFactory = httpClientFactory;
    }

    /// <inheritdoc />
    public IHttpService Create(string serviceName)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(serviceName);
        var httpClient = _httpClientFactory.CreateClient(serviceName);
        return new HttpService(httpClient);
    }
}
